import json
import argparse
import os
from tqdm import tqdm
import sys
import logging
from datetime import datetime
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import evaluate
import re

script_dir = os.path.dirname(__file__)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

parent_dir = os.path.dirname(script_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from utils import func_name_preprocessing

try:
    from varclr.models.model import Encoder
    VARCLR_AVAILABLE = True
except ImportError as e:
    VARCLR_AVAILABLE = False
    print(f"Warning: VarCLR not available. VarCLR similarity scores will be skipped. Error: {e}")

metricRouge = evaluate.load('rouge')
metricBleu = evaluate.load("bleu")


def split_words(line):
    if line is None:
        return []
    return line.lower().strip().split(' ')


# =======================
# BLEU
# =======================
def bleu_score_n(reference_tokens, prediction_tokens, n):
    """计算指定 n-gram 的 BLEU 分数"""
    if not reference_tokens or not prediction_tokens:
        return 0.0
    if n > len(prediction_tokens):
        return 0.0
    smoothie = SmoothingFunction().method1
    weights = tuple([1.0/n if i < n else 0.0 for i in range(4)])
    return sentence_bleu(
        [reference_tokens],
        prediction_tokens,
        weights=weights,
        smoothing_function=smoothie
    )


# =======================
# ROUGE-L
# =======================
def lcs_length(x, y):
    """Compute length of LCS between token lists x and y."""
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if x[i] == y[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i][j + 1], dp[i + 1][j])
    return dp[m][n]


def rouge_l_score(reference_tokens, prediction_tokens):
    if not reference_tokens or not prediction_tokens:
        return 0.0

    lcs = lcs_length(reference_tokens, prediction_tokens)
    prec = lcs / len(prediction_tokens)
    rec = lcs / len(reference_tokens)

    if prec + rec == 0:
        return 0.0
    return (2 * prec * rec) / (prec + rec)


# =======================
# Symlm
# =======================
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


def calculate_results(true_positive, false_positive, false_negative):
    if true_positive + false_positive == 0:
        return 0, 0, 0
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / (true_positive + false_negative)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return precision, recall, f1


# =======================
# predicted_function_name.json 处理
# =======================
def extract_predicted_func_name(predicted_name_str):
    """
    从 predicted_name 字段中提取函数名
    格式: "The predicted function name is <name>.</s>"
    """
    if not predicted_name_str:
        return ""
    match = re.search(r'The predicted function name is\s+([^\s.<][^\.<]*?)\s*\.\s*</s>', predicted_name_str)
    if match:
        return match.group(1).strip()
    match = re.search(r'The predicted function name is\s+(.*?)(?:\.\s*</s>|</s>|$)', predicted_name_str, re.DOTALL)
    if match:
        return match.group(1).strip().rstrip('.')
    return predicted_name_str.strip()


def extract_func_name_from_sentence(sentence):
    """
    从 "The predicted function name is <name>" 格式中提取函数名
    兼容末尾有无句号、</s> 等情况
    """
    if not sentence:
        return ""
    match = re.search(r'The predicted function name is\s+([^\s.<][^.<]*?)\s*(?:\.|</s>|$)', sentence, re.DOTALL)
    if match:
        return match.group(1).strip().rstrip('.')
    return sentence.strip()


def _compute_metrics_for_pair(n, d, word_cluster):
    """
    计算单对 (ground_truth, predicted) 的所有指标
    返回 (tp, fp, fn, symlm_score, bleu_1~4, rouge_l, bleuR, rougeR)
    """
    tp, fp, fn = 0, 0, 0
    symlm_score = (0, 0, 0)
    bleu_1 = bleu_2 = bleu_3 = bleu_4 = rouge_l = 0.0
    bleuR = rougeR = None

    if not d or d.strip() == "":
        t_proc = func_name_preprocessing(n)
        if t_proc:
            t_tokens = split_words(t_proc)
            if t_tokens:
                fn = len(t_tokens)
    else:
        t_proc = func_name_preprocessing(n)
        p_proc = func_name_preprocessing(d)
        if t_proc and p_proc:
            t_tokens = split_words(t_proc)
            p_tokens = split_words(p_proc)
            if t_tokens and p_tokens:
                tp, fp, fn = get_correct_predictions_word_cluster(t_tokens, p_tokens.copy(), word_cluster)
                symlm_score = calculate_results(tp, fp, fn)

                bleu_1 = bleu_score_n(t_tokens, p_tokens, 1)
                bleu_2 = bleu_score_n(t_tokens, p_tokens, 2)
                bleu_3 = bleu_score_n(t_tokens, p_tokens, 3)
                bleu_4 = bleu_score_n(t_tokens, p_tokens, 4)
                rouge_l = rouge_l_score(t_tokens, p_tokens)

                try:
                    bleuR = metricBleu.compute(predictions=[" ".join(p_tokens)], references=[[" ".join(t_tokens)]], smooth=True)
                except Exception as e:
                    bleuR = {"bleu": None, "error": str(e)}

                try:
                    rougeR = metricRouge.compute(predictions=[" ".join(p_tokens)], references=[" ".join(t_tokens)])
                except Exception as e:
                    rougeR = {"rougeL": None, "error": str(e)}

    return tp, fp, fn, symlm_score, bleu_1, bleu_2, bleu_3, bleu_4, rouge_l, bleuR, rougeR


def _setup_logger(log_file, log_dir):
    logs_dir = log_dir
    os.makedirs(logs_dir, exist_ok=True)
    logger = logging.getLogger(log_file)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(os.path.join(logs_dir, log_file), mode='w', encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(fh)
    return logger, fh


def _finalize_results(input_file, total, true_positive, false_positive, false_negative,
                      bleu_1_sum, bleu_2_sum, bleu_3_sum, bleu_4_sum, rouge_l_sum,
                      bleuR_sum, bleuR_count, rougeR_sum, rougeR_count,
                      varclr_sim_sum, model):
    precision, recall, f1 = calculate_results(true_positive, false_positive, false_negative)
    result_lines = [
        f"File: {input_file}",
        f"Function Name - Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}",
        f"BLEU-1 Average Score: {bleu_1_sum / total:.4f}",
        f"BLEU-2 Average Score: {bleu_2_sum / total:.4f}",
        f"BLEU-3 Average Score: {bleu_3_sum / total:.4f}",
        f"BLEU-4 Average Score: {bleu_4_sum / total:.4f}",
        f"ROUGE-L Average F1: {rouge_l_sum / total:.4f}",
    ]
    if model is not None:
        result_lines.append(f"VarCLR Average Similarity: {varclr_sim_sum / total:.4f}")
    result_lines.append(f"evaluate BLEU Average: {bleuR_sum / bleuR_count if bleuR_count > 0 else 0.0:.4f}")
    result_lines.append(f"evaluate ROUGE-L Average: {rougeR_sum / rougeR_count if rougeR_count > 0 else 0.0:.4f}")
    return "\n".join(result_lines)


def process_func_name_file(input_file, word_cluster, log_file, log_dir):
    """处理 predicted_function_name.json 格式"""
    logger, fh = _setup_logger(log_file, log_dir)

    total = 0
    varclr_sim_sum = 0.0
    true_positive, false_positive, false_negative = 0, 0, 0
    bleu_1_sum = bleu_2_sum = bleu_3_sum = bleu_4_sum = rouge_l_sum = 0.0
    bleuR_sum = rougeR_sum = 0.0
    bleuR_count = rougeR_count = 0

    model = None
    if VARCLR_AVAILABLE:
        try:
            model = Encoder.from_pretrained("varclr-codebert")
            print("VarCLR model loaded successfully")
        except Exception as e:
            print(f"Warning: Failed to load VarCLR model: {e}")

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for obj in tqdm(data, desc="Processing"):
        n = obj.get('ground_truth', '')
        predicted_raw = obj.get('predicted_name', '')
        d = extract_predicted_func_name(predicted_raw)

        total += 1
        varclr_sim = 0.0
        if model is not None and n and d:
            try:
                varclr_sim = float(model.score(n, d)[0])
                varclr_sim_sum += varclr_sim
            except Exception as e:
                logger.warning(f"VarCLR failed for ({n}, {d}): {e}")

        tp, fp, fn, symlm_score, bleu_1, bleu_2, bleu_3, bleu_4, rouge_l, bleuR, rougeR = \
            _compute_metrics_for_pair(n, d, word_cluster)

        bleu_1_sum += bleu_1; bleu_2_sum += bleu_2; bleu_3_sum += bleu_3; bleu_4_sum += bleu_4
        rouge_l_sum += rouge_l
        true_positive += tp; false_positive += fp; false_negative += fn
        if bleuR and bleuR.get("bleu") is not None:
            bleuR_sum += bleuR["bleu"]; bleuR_count += 1
        if rougeR and rougeR.get("rougeL") is not None:
            rougeR_sum += rougeR["rougeL"]; rougeR_count += 1

        log_entry = {
            "ground_truth": n, "predicted": d, "predicted_raw": predicted_raw,
            "symlm_score": symlm_score,
            "bleu_1": bleu_1, "bleu_2": bleu_2, "bleu_3": bleu_3, "bleu_4": bleu_4,
            "rouge_l": rouge_l, "bleuR": bleuR, "rougeR": rougeR,
        }
        if model is not None:
            log_entry["varclr_similarity"] = varclr_sim
        logger.info(json.dumps(log_entry, ensure_ascii=False))

    if total == 0:
        msg = "Warning: No data processed."
        logger.warning(msg); print(msg)
        logger.removeHandler(fh); fh.close()
        return msg

    result_str = _finalize_results(input_file, total, true_positive, false_positive, false_negative,
                                   bleu_1_sum, bleu_2_sum, bleu_3_sum, bleu_4_sum, rouge_l_sum,
                                   bleuR_sum, bleuR_count, rougeR_sum, rougeR_count, varclr_sim_sum, model)
    logger.info(result_str); print(result_str)
    logger.removeHandler(fh); fh.close()
    return result_str


def process_jsonl_file(input_file, word_cluster, log_file, log_dir):
    """
    处理 jsonl 格式文件，评估 gt 与 prediction 字段
    支持多种格式:
      1) {"instruction": "...", "input": "...", "proj": "...", "gt": "...", "prediction": "..."}
      2) {"instruction": "...", "input": "...", "proj": "...",
          "output": "The predicted function name is gt", 
          "prediction": "The predicted function name is pred"}
      3) {"instruction": "...", "input": "...", "proj": "...",
          "output": "The predicted function name is gt", 
          "prediction": "<output>pred</output>"}
    """
    logger, fh = _setup_logger(log_file, log_dir)

    total = 0
    varclr_sim_sum = 0.0
    true_positive, false_positive, false_negative = 0, 0, 0
    bleu_1_sum = bleu_2_sum = bleu_3_sum = bleu_4_sum = rouge_l_sum = 0.0
    bleuR_sum = rougeR_sum = 0.0
    bleuR_count = rougeR_count = 0

    model = None
    if VARCLR_AVAILABLE:
        try:
            model = Encoder.from_pretrained("varclr-codebert")
            print("VarCLR model loaded successfully")
        except Exception as e:
            print(f"Warning: Failed to load VarCLR model: {e}")

    def extract_from_output_tag(s):
        # 提取<output>xxx</output>中的xxx
        if not s:
            return ""
        match = re.search(r"<output>(.*?)</output>", s, re.DOTALL)
        if match:
            return match.group(1).strip()
        return s.strip()

    with open(input_file, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]

    for line_num, line in enumerate(tqdm(lines, desc="Processing"), 1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"Line {line_num} failed to parse: {e}")
            continue

        # 兼容多种格式
        raw_gt = obj.get("gt", "")
        raw_pred = obj.get("prediction", "") or obj.get("output", "")

        # ground truth
        if raw_gt:
            n = raw_gt
        else:
            out_sentence = obj.get("output", "")
            n = extract_func_name_from_sentence(out_sentence)

        # prediction
        if "prediction" in obj and isinstance(obj["prediction"], str) and obj["prediction"].strip().startswith("<output>"):
            d = extract_from_output_tag(obj["prediction"])
        elif "prediction" in obj:
            d = extract_func_name_from_sentence(obj["prediction"])
        elif "output" in obj:
            d = extract_func_name_from_sentence(obj["output"])
        else:
            d = ""

        total += 1
        varclr_sim = 0.0
        if model is not None and n and d:
            try:
                varclr_sim = float(model.score(n, d)[0])
                varclr_sim_sum += varclr_sim
            except Exception as e:
                logger.warning(f"VarCLR failed for ({n}, {d}): {e}")

        tp, fp, fn, symlm_score, bleu_1, bleu_2, bleu_3, bleu_4, rouge_l, bleuR, rougeR = \
            _compute_metrics_for_pair(n, d, word_cluster)

        bleu_1_sum += bleu_1; bleu_2_sum += bleu_2; bleu_3_sum += bleu_3; bleu_4_sum += bleu_4
        rouge_l_sum += rouge_l
        true_positive += tp; false_positive += fp; false_negative += fn
        if bleuR and bleuR.get("bleu") is not None:
            bleuR_sum += bleuR["bleu"]; bleuR_count += 1
        if rougeR and rougeR.get("rougeL") is not None:
            rougeR_sum += rougeR["rougeL"]; rougeR_count += 1

        log_entry = {
            "ground_truth": n, "predicted": d,
            "proj": obj.get("proj", ""),
            "symlm_score": symlm_score,
            "bleu_1": bleu_1, "bleu_2": bleu_2, "bleu_3": bleu_3, "bleu_4": bleu_4,
            "rouge_l": rouge_l, "bleuR": bleuR, "rougeR": rougeR,
        }
        if model is not None:
            log_entry["varclr_similarity"] = varclr_sim
        logger.info(json.dumps(log_entry, ensure_ascii=False))

    if total == 0:
        msg = "Warning: No data processed."
        logger.warning(msg); print(msg)
        logger.removeHandler(fh); fh.close()
        return msg

    result_str = _finalize_results(input_file, total, true_positive, false_positive, false_negative,
                                   bleu_1_sum, bleu_2_sum, bleu_3_sum, bleu_4_sum, rouge_l_sum,
                                   bleuR_sum, bleuR_count, rougeR_sum, rougeR_count, varclr_sim_sum, model)
    logger.info(result_str); print(result_str)
    logger.removeHandler(fh); fh.close()
    return result_str


def main(args):
    with open('./CodeWordNet/word_cluster.json', 'r') as f:
        word_cluster = json.load(f)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res_score_path = args.score_file
    input_path = args.input_file

    input_basename = os.path.splitext(os.path.basename(input_path))[0]
    log_file = f"{input_basename}_{timestamp}.log"
    log_dir = args.log_dir
    print(f"Logging to: {os.path.join(log_dir, log_file)}")

    if input_path.endswith('.jsonl'):
        result_str = process_jsonl_file(input_path, word_cluster, log_file, log_dir)
    else:
        result_str = process_func_name_file(input_path, word_cluster, log_file, log_dir)

    with open(res_score_path, "a", encoding="utf-8") as f:
        f.write(result_str + "\n\n")
    print(f"Result saved to {res_score_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_file', type=str, required=True)
    parser.add_argument('--log_dir', type=str, required=True, help='日志文件目录')
    parser.add_argument('--score_file', type=str, required=True, help='分数结果文件路径')
    args = parser.parse_args()
    main(args)

