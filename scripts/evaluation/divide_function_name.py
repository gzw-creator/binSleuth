import os
import json
import argparse
import sentencepiece as spm
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.corpus import wordnet
import nltk
from typing import Dict, List, Tuple
from pathlib import Path


nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)


sp = spm.SentencePieceProcessor()
sp.load('/mnt/data/binsleuth/binSleuth/scripts/evaluation/segmentation_model/segmentation.model')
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
    加载模型预测结果 (支持 JSON 数组格式和 JSONL 格式)
    
    Args:
        filepath: 预测结果文件路径 (.json 或 .jsonl)
        
    Returns:
        一个字典，映射关系为 {函数地址: 预测函数名}
    """
    print(f"[*] 正在从以下路径加载预测结果: {filepath}")
    predictions = {}
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            # 尝试读取整个文件作为 JSON 数组
            try:
                data = json.load(f)
                
                # 如果是 JSON 数组格式
                if isinstance(data, list):
                    for item in data:
                        if not isinstance(item, dict):
                            continue
                        
                        # 提取地址和新函数名
                        address_info = item.get('address', {})
                        if isinstance(address_info, dict):
                            address = address_info.get('start', '').lower()
                        else:
                            address = str(address_info).lower()
                        
                        # 使用 new_name 而不是 func_name
                        func_name = item.get('new_name', '').strip()
                        
                        if address and func_name:
                            predictions[address] = func_name
                    
                    print(f"[✓] 成功加载 {len(predictions)} 个预测函数 (JSON 数组格式)")
                    return predictions
                    
            except json.JSONDecodeError:
                # 如果不是有效的 JSON 数组，尝试作为 JSONL 处理
                f.seek(0)  # 重置文件指针
                
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line or line in ['[', ']', '[,', ',']:
                        continue
                    
                    # 移除可能的尾随逗号
                    if line.endswith(','):
                        line = line[:-1]
                    
                    try:
                        obj = json.loads(line)
                        
                        # 提取地址和新函数名
                        address_info = obj.get('address', {})
                        if isinstance(address_info, dict):
                            address = address_info.get('start', '').lower()
                        else:
                            address = str(address_info).lower()
                        
                        # 使用 new_name 而不是 func_name
                        func_name = obj.get('new_name', '').strip()
                        
                        if address and func_name:
                            predictions[address] = func_name
                            
                    except json.JSONDecodeError:
                        print(f"[!] 解析第 {line_num} 行时出错")
                        continue
                
                print(f"[✓] 成功加载 {len(predictions)} 个预测函数 (JSONL 格式)")
                        
    except FileNotFoundError as e:
        print(f"[!] 文件未找到: {e}")
        return {}
        
    return predictions

def extract_relative_path_and_filename(gt_path, pred_path):
    """
    从 ground-truth 路径和预测路径中提取相对路径和文件名信息
    
    Args:
        gt_path: ground-truth 文件路径
        pred_path: 预测结果文件路径
        
    Returns:
        tuple: (relative_path, output_filename)
        例如: ("x86_64/O0/units-2.22", "re_units_info_gain_deepseek-v3.txt")
    """
    # 从 gt_path 提取相对路径
    # 例如: output/aligned/x86_64/O0/units-2.22/units.json
    # 提取: x86_64/O0/units-2.22
    gt_parts = Path(gt_path).parts
    
    # 找到 'aligned' 后的路径部分
    try:
        aligned_idx = gt_parts.index('aligned')
        # 获取 aligned 之后到文件名之前的路径
        relative_parts = gt_parts[aligned_idx + 1:-1]  # 去掉最后的文件名
        relative_path = os.path.join(*relative_parts)
    except (ValueError, IndexError):
        # 如果找不到 'aligned'，使用父目录名
        relative_path = Path(gt_path).parent.name
    
    # 从 pred_path 提取文件名信息
    # 例如: /path/to/units_info_gain_deepseek-v3.jsonl
    # 提取策略和模型信息
    pred_filename = Path(pred_path).stem  # units_info_gain_deepseek-v3
    
    # 移除 .jsonl 扩展名，提取基础名和策略信息
    # 假设格式为: {basename}_{strategy}_{model}
    parts = pred_filename.split('_')
    
    if len(parts) >= 3:
        # 例如: ['units', 'info', 'gain', 'deepseek-v3']
        # 构造输出文件名: re_units_info_gain_deepseek-v3.txt
        output_filename = f"re_{pred_filename}.txt"
    else:
        # 如果格式不匹配，使用默认命名
        output_filename = f"re_{pred_filename}.txt"
    
    return relative_path, output_filename


def create_output_path(output_root, relative_path, filename):
    """
    创建输出目录并返回完整的输出文件路径
    
    Args:
        output_root: 输出根目录
        relative_path: 相对路径 (如 "x86_64/O0/units-2.22")
        filename: 输出文件名 (如 "re_units_info_gain_deepseek-v3.txt")
        
    Returns:
        str: 完整的输出文件路径
    """
    # 创建完整的输出目录
    output_dir = os.path.join(output_root, relative_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # 构建完整的输出文件路径
    output_file = os.path.join(output_dir, filename)
    
    return output_file


def find_json_files(root_dir):
    """
    递归查找目录下的所有 JSON 文件
    
    Args:
        root_dir: 根目录路径
        
    Returns:
        list: JSON 文件路径列表，包含相对路径信息
    """
    json_files = []
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            if file.endswith('.json'):
                file_path = os.path.join(root, file)
                # 获取相对于根目录的路径
                rel_path = os.path.relpath(file_path, root_dir)
                json_files.append((file_path, rel_path))
    
    return json_files


def match_files(gt_files, pred_files):
    """
    匹配 ground-truth 和预测文件
    
    匹配规则：
    - GT 文件: aligned/.../strip_aborttest.json
    - Pred 文件: results/.../aborttest_info_gain_deepseek-v3.jsonl
    - 匹配条件: 
        1. 相对目录路径相同
        2. GT 文件名去除 'strip_' 前缀后，是 Pred 文件名的开头部分
    
    Args:
        gt_files: ground-truth 文件列表 [(path, rel_path), ...]
        pred_files: 预测文件列表 [(path, rel_path), ...]
        
    Returns:
        list: 匹配的文件对 [(gt_path, pred_path, relative_dir), ...]
    """
    matches = []
    
    # 为了提高效率，将 pred_files 按目录分组
    pred_map = {}
    for pred_path, pred_rel in pred_files:
        pred_dir = str(Path(pred_rel).parent)
        if pred_dir not in pred_map:
            pred_map[pred_dir] = []
        pred_map[pred_dir].append((pred_path, pred_rel))

    for gt_path, gt_rel in gt_files:
        gt_dir = str(Path(gt_rel).parent)
        gt_filename = Path(gt_rel).name

        # 获取 GT 文件的基础名 (去除 'strip_' 和 '.json')
        if gt_filename.startswith('strip_'):
            gt_base_name = gt_filename[6:-5]  # 移除 'strip_' 和 '.json'
        else:
            gt_base_name = gt_filename[:-5] # 移除 '.json'

        # 在 pred_map 中查找匹配目录的文件
        if gt_dir in pred_map:
            for pred_path, pred_rel in pred_map[gt_dir]:
                pred_filename = Path(pred_rel).name
                
                # 检查预测文件名是否以 GT 基础名开头
                if pred_filename.startswith(gt_base_name):
                    # 提取公共的相对目录用于输出
                    relative_dir = gt_dir
                    matches.append((gt_path, pred_path, relative_dir))
    
    return matches


def extract_output_filename(pred_path):
    """
    从预测文件路径提取输出文件名
    
    Args:
        pred_path: 预测文件路径
        
    Returns:
        str: 输出文件名
    """
    pred_filename = Path(pred_path).stem  # units_info_gain_deepseek-v3
    return f"re_{pred_filename}.txt"


def process_file_pair(gt_path, pred_path, output_file):
    """
    处理一对 GT 和预测文件
    
    Args:
        gt_path: ground-truth 文件路径
        pred_path: 预测文件路径
        output_file: 输出文件路径
    """
    print(f"\n[*] Processing pair:")
    print(f"    GT:   {gt_path}")
    print(f"    Pred: {pred_path}")
    print(f"    Out:  {output_file}")
    
    # 加载数据
    gt_names = load_ground_truth(gt_path)
    pred_names = load_predictions(pred_path)
    
    if not gt_names or not pred_names:
        print("[!] 数据加载失败，跳过此文件对。")
        return False
    
    # 清空或创建输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        pass  # 清空文件
    
    # 处理并写入结果
    matched_count = 0
    processed_count = 0
    
    for addr, gt_name in gt_names.items():
        if addr in pred_names:
            matched_count += 1
            pred_name = pred_names[addr]
            
            # 预处理函数名
            gt_processed = func_name_preprocessing(gt_name)
            pred_processed = func_name_preprocessing(pred_name)
            
            if gt_processed and pred_processed:
                processed_count += 1
                with open(output_file, 'a', encoding='utf-8') as file:
                    file.write(f"{gt_processed}, {pred_processed},\n")
    
    print(f"[✓] 处理完成:")
    print(f"    GT 函数总数: {len(gt_names)}")
    print(f"    预测函数总数: {len(pred_names)}")
    print(f"    地址匹配数:   {matched_count}")
    print(f"    成功处理数:   {processed_count}")
    
    return True


def main(args):
    """主函数"""
    print("="*80)
    print("函数名恢复性能评估 - 批量处理")
    print("="*80)
    
    gt_root = args.gt_path
    pred_root = args.pred_path
    output_root = args.output_dir
    
    # 验证输入目录存在
    if not os.path.exists(gt_root):
        print(f"[!] Ground-Truth 根目录不存在: {gt_root}")
        return
    
    if not os.path.exists(pred_root):
        print(f"[!] 预测结果根目录不存在: {pred_root}")
        return
    
    # 查找所有文件
    print(f"\n[*] 扫描 Ground-Truth 目录: {gt_root}")
    gt_files = find_json_files(gt_root)
    print(f"[✓] 找到 {len(gt_files)} 个 JSON 文件")
    
    print(f"\n[*] 扫描预测结果目录: {pred_root}")
    pred_files = find_json_files(pred_root)
    print(f"[✓] 找到 {len(pred_files)} 个 JSONL 文件")
    
    # 匹配文件
    print(f"\n[*] 匹配文件对...")
    matches = match_files(gt_files, pred_files)
    print(f"[✓] 找到 {len(matches)} 对匹配的文件")
    
    if not matches:
        print("[!] 未找到匹配的文件对，退出。")
        return
    
    # 处理每对文件
    print("\n" + "="*80)
    print("开始批量处理")
    print("="*80)
    
    success_count = 0
    failed_count = 0
    
    for idx, (gt_path, pred_path, relative_dir) in enumerate(matches, 1):
        print(f"\n{'='*80}")
        print(f"[{idx}/{len(matches)}] 处理文件对")
        print(f"{'='*80}")
        
        # 提取输出文件名
        output_filename = extract_output_filename(pred_path)
        
        # 创建输出路径
        output_file = create_output_path(output_root, relative_dir, output_filename)
        
        # 处理文件对
        success = process_file_pair(gt_path, pred_path, output_file)
        
        if success:
            success_count += 1
        else:
            failed_count += 1
    
    # 输出总结
    print("\n" + "="*80)
    print("批量处理总结")
    print("="*80)
    print(f"总文件对数:   {len(matches)}")
    print(f"成功处理数:   {success_count}")
    print(f"失败数:       {failed_count}")
    print(f"输出目录:     {output_root}")
    print("="*80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='预处理预测的函数名用于评估（批量处理）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python divide_function_name.py \\
    --gt_path output/aligned \\
    --pred_path output/results \\
    --output_dir output/evaluation
    
  程序将自动查找并匹配：
    - GT:   output/aligned/x86_64/O0/units-2.22/units.json
    - Pred: output/results/x86_64/O0/units-2.22/units_info_gain_deepseek-v3.jsonl
    - Out:  output/evaluation/x86_64/O0/units-2.22/re_units_info_gain_deepseek-v3.txt
        """
    )
    
    parser.add_argument(
        '-g','--gt_path',
        type=str,
        required=True,
        help='Ground-Truth 根目录（将递归查找所有 .json 文件）'
    )
    
    parser.add_argument(
        '-p','--pred_path',
        type=str,
        required=True,
        help='预测结果根目录（将递归查找所有 .jsonl 文件）'
    )
    
    parser.add_argument(
        '-o', '--output_dir',
        type=str,
        required=True,
        help='输出根目录（将自动创建子目录结构）'
    )
    
    args = parser.parse_args()
    main(args)
