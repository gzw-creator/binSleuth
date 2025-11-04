import os
import json
import argparse
import sentencepiece as spm
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.corpus import wordnet
import nltk
from typing import Dict, List, Tuple


nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)


sp = spm.SentencePieceProcessor()
sp.load('/home/zzw/Desktop/binSleuth/scripts/evaluation/segmentation_model/segmentation.model')
lem = WordNetLemmatizer()


def get_pos(treebank_tag):
    """
    get the pos of a treebank tag
    """
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return None # for easy if-statement


def func_name_segmentation(word):
    """
    Segment concatenated words into individual words
    """
    res = sp.encode_as_pieces(word)
    res[0] = res[0][1:]
    return res


def func_name_preprocessing(func_name):
    """
    Preprocess function name by:
        - tokenize whole name into words
        - remove digits
        - segment concatenated words
        - lemmatize words
    """
    func_name = func_name.lower()
    # split whole name into words and remove digits
    func_name = func_name.replace('_', ' ')
    tmp = ''
    for c in func_name:
        if not c.isalpha():  # filter out numbers and other special characters, e.g. '_' and digits
            tmp = tmp + ' '
        elif c.isupper():
            tmp = tmp + ' ' + c
        else:
            tmp = tmp + c
    tmp = tmp.strip()
    tmp = tmp.split(' ')

    res = []
    i = 0
    while i < len(tmp):
        cap = ''
        t = tmp[i]

        # handle series of capital letters: e.g., SHA, MD
        while i < len(tmp) and len(tmp[i]) == 1:
            cap = cap + tmp[i]
            i += 1
        if len(cap) == 0:
            res.append(t)
            i += 1
        else:
            res.append(cap)

    # lemmatize words
    words = []
    for word in res:
        if not isinstance(word, str) or word == '':
            continue
        words.append(word)
    tokens = nltk.pos_tag(words)
    res = []
    for word, tag in tokens:
        wntag = get_pos(tag)
        if wntag is None:  # not supply tag in case of None
            word = lem.lemmatize(word)
        else:
            word = lem.lemmatize(word, pos=wntag)
        res.append(word)

    # segment concatenated words
    final_words = []
    for word in res:
        if not isinstance(word, str) or word == '':
            continue
        splited = func_name_segmentation(word)
        for w in splited:
            if not isinstance(w, str) or w == '':
                continue
            final_words.append(w)

    if len(final_words) == 0:
        return None
    
    resulting_name = ' '.join(final_words)
    return resulting_name.lower()

def load_ground_truth(filepath: str) -> Dict[str, str]:
    """
    加载 ground-truth 数据 (units.json)
    
    Args:
        filepath: ground-truth JSON 文件路径
        
    Returns:
        一个字典，映射关系为 {函数地址: 真实函数名}
    """
    print(f"[*] 正在从以下路径加载 Ground-Truth 数据: {filepath}")
    ground_truth = {}
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"[!] 文件加载或解析失败: {e}")
        return {}

    for item in data:
        if not isinstance(item, dict):
            continue
        
        # 提取函数地址和名称
        # address 可能是字符串 "0x2d60" 或字典 {"start": "0x2d60", "end": "..."}
        address_info = item.get('address')
        address = None
        
        if isinstance(address_info, str):
            address = address_info.lower()
        elif isinstance(address_info, dict):
            address = address_info.get('start', '').lower()
            
        func_name = item.get('func_name', '').strip()
        
        if func_name and address:
            ground_truth[address] = func_name
            
    print(f"[✓] 成功加载 {len(ground_truth)} 个 Ground-Truth 函数")
    return ground_truth

def load_predictions(filepath: str) -> Dict[str, str]:
    """
    加载模型预测结果 (renamed_functions.jsonl)
    
    Args:
        filepath: 预测结果 JSONL 文件路径
        
    Returns:
        一个字典，映射关系为 {函数地址: 预测函数名}
    """
    print(f"[*] 正在从以下路径加载预测结果: {filepath}")
    predictions = {}
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    obj = json.loads(line)
                    address = obj.get('address', {}).get('start', '').lower()
                    func_name = obj.get('func_name', '').strip()
                    
                    if address and func_name:
                        predictions[address] = func_name
                        
                except json.JSONDecodeError:
                    print(f"[!] 解析第 {line_num} 行时出错")
                    continue
                    
    except FileNotFoundError as e:
        print(f"[!] 文件未找到: {e}")
        return {}
        
    print(f"[✓] 成功加载 {len(predictions)} 个预测函数")
    return predictions

def main(args):
    
    """主函数"""
    print("="*80)
    print("函数名恢复性能评估")
    print("="*80)
    
    gt_path = "/home/zzw/Desktop/binSleuth/output/aligned/x86_64/O0/units-2.22/units.json"
    pred_path = "/home/zzw/Desktop/binSleuth/output/results/renamed_functions_dpv3_random.jsonl"
    
    gt_names = load_ground_truth(gt_path)
    pred_names = load_predictions(pred_path)
    
    if not gt_names or not pred_names:
        print("[!] 数据加载失败，评估中止。")
        return
    
    for addr, gt_name in gt_names.items():
        if addr in pred_names:
            pred_name = pred_names[addr]
            gt_name = func_name_preprocessing(gt_name)
            pred_name = func_name_preprocessing(pred_name)
            with open(os.path.join(args.output_dir, 'processed_dpv3_random_predicted_function_name.txt'), 'a') as file:
                file.write(f"{gt_name}, {pred_name},\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess the predicted function name for evaluation.')
    parser.add_argument('-o', '--output_dir', type=str, required=True,
        # default='',
        help='Directory to save the evaluation results.')
    args = parser.parse_args()

    main(args)
    