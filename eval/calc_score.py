"""Evaluate prediction JSONL and export scored light records without code text."""
import argparse
from collections import Counter
from itertools import islice
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def extract_name(text):
    if not isinstance(text, str):
        raise ValueError('Function names and predictions must be strings')
    tagged = re.search(r'<output>(.*?)</output>', text, re.DOTALL | re.IGNORECASE)
    if tagged:
        return tagged.group(1).strip()
    text = text.split('</s>', 1)[0].strip()
    text = re.sub(r'^The predicted function name is\s+', '', text)
    return text.strip().rstrip('.')


def get_correct_predictions_word_cluster(target, prediction, word_cluster):
    true_positive, false_positive, false_negative = 0, 0, 0
    replacement = dict()
    skip = set()

    for j, p in enumerate(prediction):
        if p in target:
            skip.add(j)

    for i, t in enumerate(target):
        for j, p in enumerate(prediction):
            if t != p and j not in replacement and j not in skip:
                if t in word_cluster and p in word_cluster:
                    if set(word_cluster[t]).intersection(set(word_cluster[p])):
                        replacement[j] = t

    for k, v in replacement.items():
        prediction[k] = v

    if target == prediction:
        true_positive = len(target)
    else:
        target = set(target)
        prediction = set(prediction)
        true_positive += len(target.intersection(prediction))
        false_negative += len(target.difference(prediction))
        false_positive += len(prediction.difference(target))

    return true_positive, false_positive, false_negative



def score_pair(truth, prediction, clusters, preprocess):
    target = (preprocess(truth) or '').split() if truth else []
    predicted = (preprocess(prediction) or '').split() if prediction else []
    if target and predicted:
        counts = get_correct_predictions_word_cluster(target, predicted.copy(), clusters)
    else:
        counts = (0, len(set(predicted)), len(set(target)))
    return counts, target, predicted


def evaluate_file(input_path, output_path, clusters, preprocess, encoder=None,
                  batch_size=64):
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Input and output must differ')
    if output_path.exists():
        raise FileExistsError(f'Output already exists: {output_path}')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix+'.tmp')
    import evaluate
    metric_bleu = evaluate.load("bleu")
    metric_rouge = evaluate.load("rouge")
    totals = Counter()
    try:
        with input_path.open(encoding='utf-8') as source, temporary.open('w', encoding='utf-8') as target:
            numbered = ((i, line) for i, line in enumerate(source, 1) if line.strip())
            while batch := list(islice(numbered, batch_size)):
                results = []
                for line_no, line in batch:
                    row = json.loads(line)
                    if 'ground-truth' not in row and 'output' in row:
                        row['ground-truth'] = row['output']
                    for field in ('ground-truth', 'prediction'):
                        if not isinstance(row.get(field), str):
                            raise ValueError(f'{input_path}:{line_no}: {field} must be a string')
                    truth = extract_name(row['ground-truth'])
                    predicted = extract_name(row['prediction'])
                    counts, ref, pred = score_pair(truth, predicted, clusters, preprocess)
                    result = {key: row[key] for key in
                              ('id', 'proj', 'arch', 'opt', 'input_tokens', 'tokens', 'code_tokens', 'user_tokens',
                               'chunk_time_sec', 'selection_time_sec', 'formatting_time_sec',
                               'compress_time_sec', 'inference_time_sec', 'end_to_end_time_sec')
                              if key in row}
                    result.update({'ground-truth': truth, 'prediction': predicted})
                    result.update(zip(('tp', 'fp', 'fn'), counts))
                    reference, prediction = ' '.join(ref), ' '.join(pred)
                    bleu = (metric_bleu.compute(predictions=[prediction],
                                               references=[[reference]], smooth=True)['bleu']
                            if ref and pred else None)
                    rouge = metric_rouge.compute(
                        predictions=[prediction], references=[reference],
                        rouge_types=['rougeL'], use_aggregator=False)['rougeL'][0]
                    result.update(bleu=bleu, rouge_l=rouge, varclr=0.)
                    results.append(result)
                if encoder is None:
                    raise RuntimeError('Full evaluation requires a VarCLR encoder')
                valid = [r for r in results if r['ground-truth'] and r['prediction']]
                if valid:
                    import torch
                    with torch.no_grad():
                        scores = encoder.score([r['ground-truth'] for r in valid], [r['prediction'] for r in valid])
                    if len(scores) != len(valid):
                        raise ValueError('VarCLR returned the wrong number of scores')
                    for result, score in zip(valid, scores):
                        if not math.isfinite(float(score)):
                            raise ValueError('VarCLR returned a nonfinite score')
                        result['varclr'] = float(score)
                for result in results:
                    target.write(json.dumps(result, ensure_ascii=False)+'\n')
                    totals['samples'] += 1
                    for key in ('tp', 'fp', 'fn'):
                        totals[key] += result[key]
                    totals['rouge_l_sum'] += result['rouge_l']
                    totals['varclr_sum'] += result['varclr']
                    if result['bleu'] is not None:
                        totals['bleu_sum'] += result['bleu']
                        totals['bleu_samples'] += 1
                if totals['samples'] % (batch_size*20) == 0:
                    print(f"Scored {totals['samples']} rows", flush=True)
        if not totals['samples']:
            raise ValueError('Input contains no records')
        temporary.replace(output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    denominator = 2*totals['tp']+totals['fp']+totals['fn']
    summary = dict(samples=totals['samples'], tp=totals['tp'], fp=totals['fp'], fn=totals['fn'],
                   f1=2*totals['tp']/denominator if denominator else 0.)
    summary.update(bleu=totals['bleu_sum']/totals['bleu_samples'] if totals['bleu_samples'] else None,
                   rouge_l=totals['rouge_l_sum']/totals['samples'],
                   varclr=totals['varclr_sum']/totals['samples'])
    print(json.dumps(summary, indent=2))
    print(f'Saved {output_path}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--input', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, help='Default: <input_stem>_light.jsonl; strips trailing _pre')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', default='cpu', help='VarCLR device, e.g. cpu or cuda:0')
    parser.add_argument('--varclr-cache', type=Path, default=HERE/'saved')
    parser.add_argument('--varclr-model-path', type=Path, help='Local VarCLR-CodeBERT checkpoint directory')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.output is None:
        stem = args.input.stem.removesuffix('_pre')
        args.output = args.input.with_name(stem+'_light.jsonl')
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must differ")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    from utils import func_name_preprocessing, sp
    if sp is None:
        raise RuntimeError('SentencePiece and eval/segmentation_model/segmentation.model are required')
    clusters = json.loads((HERE/'CodeWordNet'/'word_cluster.json').read_text())
    from varclr.models.encoders import BERT, Encoder
    encoder = (BERT(str(args.varclr_model_path)) if args.varclr_model_path else
               Encoder.from_pretrained('varclr-codebert', save_path=str(args.varclr_cache)))
    encoder.to(args.device).eval()
    evaluate_file(args.input, args.output, clusters, func_name_preprocessing,
                  encoder, args.batch_size)


if __name__ == '__main__':
    main()
