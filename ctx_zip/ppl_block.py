import torch
import numpy as np
import math
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer


class EntropyChunking:
    def __init__(self, model, tokenizer, device=None):
        self.model = model
        self.tokenizer = tokenizer

        if device is None:
            self.device = model.device
        else:
            self.device = device

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def split_into_sentences(self, text: str) -> List[str]:
        text_with_markers = text.replace('\n\n', '\n__EMPTY_LINE__\n')
        lines = text_with_markers.split('\n')
        sentences = [' ' if line == '__EMPTY_LINE__' else line for line in lines]
        return sentences

    def calculate_sentence_ppl(self, sentences: List[str]) -> List[float]:
        text = "\n".join(sentences)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True
        ).to(self.device)

        input_ids = inputs.input_ids[0]

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]

        log_probs = []
        for i in range(1, len(input_ids)):
            token_id = input_ids[i]
            log_prob = torch.log_softmax(logits[i-1], dim=-1)[token_id]
            log_probs.append(log_prob.item())

        ppls = []
        offset = 0

        for sentence in sentences:
            tokens = self.tokenizer.encode(sentence, add_special_tokens=False)

            if len(tokens) == 0:
                ppls.append(float('nan'))
                continue

            sent_log_probs = log_probs[offset: offset + len(tokens)]
            offset += len(tokens)

            if not sent_log_probs:
                ppls.append(float('inf'))
                continue

            avg_log_prob = sum(sent_log_probs) / len(sent_log_probs)
            ppl = math.exp(-avg_log_prob)

            ppls.append(math.log2(ppl))

        return ppls

    def calculate_adaptive_thresholds(self, ppls: List[float], k: float = 2.5):

        valid = [p for p in ppls if not math.isinf(p) and not math.isnan(p)]

        if len(valid) < 3:
            return {'std': 0.1}

        diffs = []
        for i in range(len(valid) - 1):
            if valid[i] < 1e-4:   
                continue

            diff = abs(valid[i] - valid[i + 1]) / (valid[i] + 1e-6)

            if not math.isnan(diff) and not math.isinf(diff):
                diffs.append(diff)

        if len(diffs) < 2:
            return {'std': 0.1}

        diffs = np.array(diffs)

        median = np.median(diffs)

        mad = np.median(np.abs(diffs - median))

        if mad < 1e-6:
            mad = 1e-6

        threshold = median + k * mad

        return {'std': float(threshold)}

    def find_ppl_spikes_adaptive(self, values: List[float], threshold: float):
        spikes = []
        for i in range(1, len(values) - 1):
            cur, left, right = values[i], values[i - 1], values[i + 1]

            if cur - left >= threshold or cur - right >= threshold:
                spikes.append(i)

        return spikes

    def chunk_text_adaptive(self, text: str, k: float = 0.3) -> List[str]:
        sentences = self.split_into_sentences(text)

        
        ppls = self.calculate_sentence_ppl(sentences)
        

        thresholds = self.calculate_adaptive_thresholds(ppls, k)

        
        spike_indices = self.find_ppl_spikes_adaptive(
            ppls,
            thresholds['std']
        )

        chunks = []

        split_points = [0] + [idx + 1 for idx in spike_indices] + [len(sentences)]

        for i in range(len(split_points) - 1):
            start, end = split_points[i], split_points[i + 1]
            chunks.append("\n".join(sentences[start:end]))

        return chunks