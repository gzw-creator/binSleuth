"""Table 4 semantic ablations using the manuscript-aligned compressor."""
import random
import re
import math
import torch
import os
import hashlib
from collections import OrderedDict

from ctx_zip import CodeCompressor, parse_sample
from common.prompt_format import LEXEMES, normalize_code, prompt_ids
from common.compression_timing import start_timing, format_code

STRINGS = re.compile(r'"(?:\\.|[^"\\])*"')
CALLS = re.compile(r'\b([A-Za-z_$][\w$]*)\s*\(')
KEYWORDS = {'if','for','while','switch','sizeof','return','catch','alignof',
            '__attribute__','__declspec','defined','typeof'}


def priority_density(code, tokens):
    """Lexical library-call proxy; no unavailable import metadata is invented."""
    lexemes = LEXEMES.findall(code)
    strings = sum(token.startswith('"') for token in lexemes)
    without_strings = ''.join(' ' if token.startswith(('"', "'", '//', '/*')) else token
                              for token in lexemes)
    calls = sum(name not in KEYWORDS and not re.fullmatch(r'(?:sub|loc|j_sub|nullsub|unk|off)_[0-9A-Fa-f]+', name)
                for name in CALLS.findall(without_strings))
    return (strings+calls)/max(tokens,1)


def greedy_selection(order, weights, budget):
    selected = set()
    for index in order:
        if weights[index] <= budget:
            selected.add(index)
            budget -= weights[index]
    return selected


def restore_chunks(chunks, selected):
    parts=[]
    for index,chunk in enumerate(chunks):
        if index in selected:
            parts.append(chunk)
        elif not parts or parts[-1] != '// ...':
            parts.append('// ...')
    return '\n'.join(parts)


class ScoreCache(OrderedDict):
    """Bounded process-local LRU with fixed-size keys; never stores code text."""
    def __init__(self, limit=50000):
        super().__init__()
        self.limit = limit

    @staticmethod
    def digest(key):
        if isinstance(key, bytes):
            return key
        parts = key if isinstance(key, tuple) else (key,)
        digest = hashlib.sha256()
        for part in parts:
            data = part.encode('utf-8')
            digest.update(len(data).to_bytes(8, 'big'))
            digest.update(data)
        return digest.digest()

    def __contains__(self, key):
        return super().__contains__(self.digest(key))

    def __getitem__(self, key):
        hashed = self.digest(key)
        value = super().__getitem__(hashed)
        self.move_to_end(hashed)
        return value

    def __setitem__(self, key, value):
        hashed = self.digest(key)
        super().__setitem__(hashed, value)
        self.move_to_end(hashed)
        if len(self) > self.limit:
            OrderedDict.__delitem__(self, next(iter(self)))


class VariantCompressor(CodeCompressor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunker.calculate_sentence_ppl = self.line_log2_ppls
        self.shared_scores = {name: ScoreCache() for name in ('log_ppl', 'conditioned')}
        # BF16 batch differences are accepted for this dataset build.
        self.line_batch_size = max(1, int(os.environ.get('RQ2_LINE_BATCH_SIZE', '256')))
        self.condition_batch_size = max(1, int(os.environ.get('RQ2_CONDITION_BATCH_SIZE', '64')))
        self.batch_caps = dict(line=min(32,self.line_batch_size),
                               condition=min(8,self.condition_batch_size))
        self.memory_reserve = float(os.environ.get('RQ2_MEMORY_RESERVE_GIB', '8'))*1024**3
        print(f'Adaptive GPU scoring: line_max={self.line_batch_size}, '
              f'condition_max={self.condition_batch_size}, reserve_gib={self.memory_reserve/1024**3:g}', flush=True)

    def _batch_limit(self, kind, sequence_tokens, scored_tokens):
        maximum = self.line_batch_size if kind == 'line' else self.condition_batch_size
        if not hasattr(self, 'batch_caps') or str(self.device) == 'cpu':
            return maximum
        free, _ = torch.cuda.mem_get_info(self.device)
        reusable = torch.cuda.memory_reserved(self.device)-torch.cuda.memory_allocated(self.device)
        available = max(0, free+reusable-self.memory_reserve)
        config = self.model.config
        # Include BF16 logits, FP32 conversion/loss workspace and activations.
        per_item = scored_tokens*config.vocab_size*12 + sequence_tokens*config.hidden_size*32
        capacity = max(1, int(available/max(per_item,1)))
        return max(1,min(maximum,self.batch_caps[kind],capacity))

    def _batch_feedback(self, kind, count, oom=False):
        if not hasattr(self, 'batch_caps'):
            return
        if not hasattr(self,'batch_peak'):
            self.batch_peak = {}
            self.batch_last = {}
        if not oom:
            self.batch_last[kind] = count
            self.batch_peak[kind] = max(count,self.batch_peak.get(kind,0))
        previous = self.batch_caps[kind]
        if not hasattr(self,'batch_cooldown'):
            self.batch_cooldown = {}
        maximum = self.line_batch_size if kind == 'line' else self.condition_batch_size
        if oom:
            updated = max(1,count//2)
            self.batch_cooldown[kind] = 8
        elif self.batch_cooldown.get(kind,0):
            self.batch_cooldown[kind] -= 1
            return
        elif count >= previous:
            updated = min(maximum,previous*2)
        else:
            return
        self.batch_caps[kind] = updated
        if updated != previous:
            print(f'Adaptive {kind} batch cap: {previous} -> {updated}'
                  f' ({"OOM backoff" if oom else "successful batch"})',flush=True)

    def line_log2_ppls(self, sentences):
        # Keep results independently of the bounded cross-sample cache.
        scores = {}
        buckets = {}
        for line in dict.fromkeys(sentences):
            if line in self.cache['log_ppl']:
                scores[line] = self.cache['log_ppl'][line]
                continue
            ids = self._ids(line, False)
            if not ids:
                scores[line] = float('inf')
                self.cache['log_ppl'][line] = scores[line]
            elif len(ids)+len(self._start_ids()) > self.model.config.max_position_embeddings or self.line_batch_size == 1:
                scores[line] = self.get_log_ppl(line)
            else:
                buckets.setdefault(len(ids), []).append((line, ids))
        # Equal lengths avoid padding and preserve independent causal positions.
        for size, entries in buckets.items():
            offset = 0
            while offset < len(entries):
                batch_limit = self._batch_limit('line',size+len(self._start_ids()),size+1)
                scores.update(self._score_line_batch(entries[offset:offset + batch_limit], size))
                offset += batch_limit
        return [scores[line]/math.log(2) for line in sentences]

    def _line_batch_values(self, batch, size):
        inputs = torch.tensor([self._start_ids() + ids for _, ids in batch],
                              dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(input_ids=inputs, use_cache=False,
                                logits_to_keep=size+1).logits[:, -size-1:-1].float()
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), inputs[:, -size:].reshape(-1),
                reduction='none').reshape(len(batch), size)
            return [value / size for value in losses.sum(dim=1).tolist()]

    def _score_line_batch(self, batch, size):
        # Catch outside the forward frame so failed GPU tensors can be released.
        scores = None
        try:
            scores = self._line_batch_values(batch, size)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        if scores is None:
            torch.cuda.empty_cache()
            self._batch_feedback('line',len(batch),oom=True)
            middle = len(batch) // 2
            print(f'Line batch OOM: splitting {len(batch)} lines', flush=True)
            results = self._score_line_batch(batch[:middle], size)
            results.update(self._score_line_batch(batch[middle:], size))
            return results
        for (line, _), score in zip(batch, scores):
            self.cache['log_ppl'][line] = score
        self._batch_feedback('line',len(batch))
        return {line: score for (line, _), score in zip(batch, scores)}

    def _condition_batch_values(self, batch, query_ids):
        width = max(len(prefix) for _,prefix in batch)+len(query_ids)
        values, masks = [], []
        for _,prefix in batch:
            ids = prefix+query_ids
            padding = width-len(ids)
            values.append([0]*padding+ids)
            masks.append([0]*padding+[1]*len(ids))
        inputs = torch.tensor(values,dtype=torch.long,device=self.device)
        mask = torch.tensor(masks,dtype=torch.long,device=self.device)
        positions = (mask.cumsum(-1)-1).clamp_min(0)
        size = len(query_ids)
        with torch.no_grad():
            logits = self.model(input_ids=inputs,attention_mask=mask,position_ids=positions,
                                use_cache=False,logits_to_keep=size+1).logits[:,-size-1:-1].float()
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1,logits.shape[-1]),inputs[:,-size:].reshape(-1),
                reduction='none').reshape(len(batch),size)
            return losses.mean(1).tolist()

    def _score_condition_batch(self, batch, query_ids, base, query):
        scores = None
        try:
            scores = self._condition_batch_values(batch,query_ids)
        except torch.cuda.OutOfMemoryError:
            if len(batch)==1:
                raise
        if scores is None:
            torch.cuda.empty_cache()
            self._batch_feedback('condition',len(batch),oom=True)
            middle = len(batch)//2
            self._score_condition_batch(batch[:middle],query_ids,base,query)
            self._score_condition_batch(batch[middle:],query_ids,base,query)
            return
        for (context,_),conditioned in zip(batch,scores):
            self.cache['conditioned'][context,query] = (
                base-conditioned if math.isfinite(base) and math.isfinite(conditioned) else 0.0)
        self._batch_feedback('condition',len(batch))

    def prefetch_condition_scores(self, contexts, query):
        """Batch independent contexts; retain original rolling-window scoring."""
        query_ids = self._ids(query,False)
        if not query_ids:
            return
        pending = []
        for context in dict.fromkeys(contexts):
            if (context,query) in self.cache['conditioned']:
                continue
            prefix = self._start_ids()+self._ids(context+'\n\n',False)
            if len(prefix)+len(query_ids)>self.model.config.max_position_embeddings:
                self.get_condition_ppl(context,query)
            else:
                pending.append((context,prefix))
        if not pending:
            return
        base = self.get_log_ppl(query)
        pending.sort(key=lambda item:len(item[1]))
        offset = 0
        while offset<len(pending):
            limit = self._batch_limit('condition',len(pending[offset][1])+len(query_ids),len(query_ids)+1)
            # Similar prefix lengths bound padding and make the estimate conservative.
            stop = offset+1
            while stop<min(offset+limit,len(pending)) and len(pending[stop][1])<=max(128,2*len(pending[offset][1])):
                stop += 1
            width = len(pending[stop-1][1])+len(query_ids)
            stop = min(stop,offset+self._batch_limit('condition',width,len(query_ids)+1))
            self._score_condition_batch(pending[offset:stop],query_ids,base,query)
            offset = stop

    def allocate_token_budget(self, sample, total_budget, *args, **kwargs):
        contexts = [item['code'] for item in sample.get('strip_normal_context',[]) if item.get('code','').strip()]
        self.prefetch_condition_scores(contexts,self.build_query(sample['strip_code']))
        return super().allocate_token_budget(sample,total_budget,*args,**kwargs)

    def _mean_nll(self, input_ids, prefix_ids=None):
        """Score all query tokens with the checkpoint's native context window.

        Long sequences use rolling windows rather than discarding query labels.
        Only logits for scored tokens and their predecessor are materialized.
        """
        if not input_ids:
            return float('inf')
        prefix = self._start_ids() if prefix_ids is None else prefix_ids
        full = prefix + input_ids
        window = self.model.config.max_position_embeddings
        stride = min(1024, window-1) if len(full) > window else len(input_ids)
        total = 0.0
        for offset in range(0, len(input_ids), stride):
            size = min(stride, len(input_ids)-offset)
            end = len(prefix)+offset+size
            ids = full[max(0,end-window):end]
            inputs = torch.tensor([ids],dtype=torch.long,device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=inputs, use_cache=False,
                                    logits_to_keep=size+1).logits[0,-size-1:-1].float()
                loss = torch.nn.functional.cross_entropy(logits,inputs[0,-size:],reduction='sum')
            total += loss.item()
        return total/len(input_ids)

    def serialized_input_length(self, code):
        return len(prompt_ids(self.tokenizer, code.strip(),
                              instruction=self.instruction.strip(), template=self.prompt_template))

    def compress_function(self, code, query, budget):
        if self.selection == 'semantic':
            chunks = self.chunker.chunk_text_adaptive(code,self.threshold_k)
            self.prefetch_condition_scores(chunks,query)
            return super().compress_function(code, query, budget)
        chunks=self.chunker.chunk_text_adaptive(code,self.threshold_k)
        weights=[max(self.get_token_length(chunk),1) for chunk in chunks]
        order=list(range(len(chunks)))
        if self.selection=='random':
            # Reinitialize on each budget retry, preserving the ranking.
            random.Random(self.seed+self.function_index).shuffle(order)
        elif self.selection=='heuristic':
            order.sort(key=lambda i:(-priority_density(chunks[i],weights[i]),i))
        else:
            raise ValueError(self.selection)
        return restore_chunks(chunks,greedy_selection(order,weights,max(int(budget),0)))

    def compress_variant(self, sample, budget, selection, formatting):
        start_timing(self)
        self.selection=selection
        query=self.build_query(sample['strip_code'])
        functions=[sample['strip_code']]+[c['code'] for c in sample['strip_normal_context'] if c['code'].strip()]
        counts=[len(self.chunker.chunk_text_adaptive(code,self.threshold_k)) for code in functions]
        marker_layout='\n\n'.join('\n'.join(['// ...']*n) for n in counts)
        overhead=self.serialized_input_length(marker_layout)
        capacity=max(budget-overhead,0)
        while True:
            allocation=self.allocate_token_budget(sample,capacity)
            parts=[]
            for self.function_index,(function,limit) in enumerate(allocation):
                parts.append(self.compress_function(function['code'],query,limit))
            code='\n\n'.join(parts)
            if formatting:
                code=format_code(self, code, normalize_code)
            actual=self.serialized_input_length(code)
            if actual<=budget:
                return code
            if not capacity:
                raise ValueError('Prompt overhead alone exceeds budget')
            capacity=max(0,capacity-max(actual-budget,1))

    def build_variants(self, row, subset, budget, seed):
        self.instruction=row['instruction']
        self.seed=seed
        self.cache={'log_ppl':self.shared_scores['log_ppl'], 'len':{},
                    'conditioned':self.shared_scores['conditioned']}
        self.chunker.cache.clear()
        sample=parse_sample(row)
        results={}
        choices=[('ctxzip_wo_fr','semantic',False)]
        if subset=='long':
            choices += [('random_chunk_select','random',True),('string_lib_heuristic','heuristic',True)]
        for name,selection,formatting in choices:
            code=self.compress_variant(sample,budget,selection,formatting)
            results[name]=dict(row,input=code, **self.compression_timing.result())
        # Formatting is the sole difference: never rerun allocation or selection.
        base = results['ctxzip_wo_fr']
        start_timing(self)
        code = format_code(self, base['input'], normalize_code)
        timing = self.compression_timing.result()
        for key in ('chunk_time_sec', 'selection_time_sec', 'formatting_time_sec'):
            timing[key] += base[key]
        timing['compress_time_sec'] = sum(timing[key] for key in ('chunk_time_sec', 'selection_time_sec', 'formatting_time_sec'))
        results['ctxzip'] = dict(base, input=code, **timing)
        return results
