import re
from collections import defaultdict

score_file = "/mnt/data/care/binSleuth/eval/score/res_score_cl7b.txt"

# 用于存储每个文件的F1分数，key为文件名，value为[(路径, F1分数)]
f1_scores = defaultdict(list)

with open(score_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

current_file = None
for line in lines:
    file_match = re.match(r"File:\s*(.*)", line)
    if file_match:
        current_file = file_match.group(1).strip()
        current_name = current_file.split("/")[-1]
    elif "F1 Score:" in line and current_file:
        f1 = float(re.search(r"F1 Score:\s*([0-9.]+)", line).group(1))
        f1_scores[current_name].append((current_file, f1))

# 查找所有基准和所有变体，展示全部比较结果
results = []
for base_name, base_list in f1_scores.items():
    if base_name.endswith("_test_pre.jsonl"):
        # 变体名集合
        variant_names = [
            base_name.replace("_test_pre.jsonl", "_test_no_newlines_pre.jsonl"),
            base_name.replace("_test_pre.jsonl", "_test_no_spaces_pre.jsonl"),
            base_name.replace("_test_pre.jsonl", "_test_no_comments_pre.jsonl"),
        ]
        # 遍历所有基准（可能有多个目录下的同名文件）
        for base_path, base_f1 in base_list:
            for variant_name in variant_names:
                # 遍历所有同名变体（可能有多个目录下的同名文件）
                for variant_path, variant_f1 in f1_scores.get(variant_name, []):
                    results.append((base_path, variant_path, base_f1, variant_f1, base_f1 - variant_f1))

# 输出全部结果
for base_path, variant_path, base_f1, var_f1, diff in results:
    print(f"Base: {base_path}, Variant: {variant_path}")
    print(f"F1 Score (Base): {base_f1:.4f}, F1 Score (Variant): {var_f1:.4f}, Diff: {diff:.4f}\n")
