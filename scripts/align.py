#!/usr/bin/env python3
"""
对齐 strip 和 unstrip 版本的反编译结果
通过函数地址匹配，生成包含函数名、strip代码和unstrip代码的对齐数据
"""

import os
import json
import argparse
from pathlib import Path


def load_json_file(file_path):
    """
    加载 JSON 文件
    
    Args:
        file_path: JSON 文件路径
        
    Returns:
        dict: JSON 数据
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[!] Error loading {file_path}: {e}")
        return {}


def align_functions(strip_data, unstrip_data):
    """
    通过函数地址对齐 strip 和 unstrip 的函数
    
    Args:
        strip_data: strip 版本的数据
        unstrip_data: unstrip 版本的数据
        
    Returns:
        list: 对齐后的函数列表，每个元素包含 func_name, strip_code, unstrip_code
    """
    aligned_results = []
    
    # 构建 strip 版本的地址到函数的映射
    strip_addr_map = {}
    for func_name, func_data in strip_data.items():
        if 'function_address' in func_data:
            start_addr = func_data['function_address'].get('start', '')
            if start_addr:
                strip_addr_map[start_addr] = {
                    'name': func_name,
                    'code': func_data.get('decomp_code', ''),
                    'data': func_data
                }
    
    # 遍历 unstrip 版本，通过地址匹配
    matched_count = 0
    unmatched_count = 0
    
    for func_name, func_data in unstrip_data.items():
        if 'function_address' not in func_data:
            continue
        
        start_addr = func_data['function_address'].get('start', '')
        unstrip_code = func_data.get('decomp_code', '')
        
        # 通过地址在 strip 版本中查找对应函数
        if start_addr in strip_addr_map:
            strip_info = strip_addr_map[start_addr]
            strip_code = strip_info['code']
            strip_name = strip_info['name']
            
            aligned_results.append({
                'func_name': func_name,  # unstrip 版本的真实函数名
                'strip_name': strip_name,  # strip 版本的函数名（通常是 sub_XXXX）
                'strip_code': strip_code,
                'unstrip_code': unstrip_code,
                'address': start_addr
            })
            
            matched_count += 1
        else:
            # 没有匹配到，可能是 strip 后丢失的函数
            aligned_results.append({
                'func_name': func_name,
                'strip_name': None,
                'strip_code': None,
                'unstrip_code': unstrip_code,
                'address': start_addr
            })
            
            unmatched_count += 1
    
    print(f"[✓] Matched: {matched_count} functions")
    print(f"[!] Unmatched: {unmatched_count} functions")
     
    return aligned_results


def process_file_pair(strip_file, unstrip_file, output_file):
    """
    处理一对 strip 和 unstrip 文件
    
    Args:
        strip_file: strip 版本的 JSON 文件路径
        unstrip_file: unstrip 版本的 JSON 文件路径
        output_file: 输出文件路径
        
    Returns:
        bool: 是否成功
    """
    print(f"\n[*] Processing:")
    print(f"    Strip: {strip_file}")
    print(f"    Unstrip: {unstrip_file}")
    
    # 加载数据
    strip_data = load_json_file(strip_file)
    unstrip_data = load_json_file(unstrip_file)
    
    if not strip_data or not unstrip_data:
        print("[!] Failed to load data")
        return False
    
    print(f"[*] Strip functions: {len(strip_data)}")
    print(f"[*] Unstrip functions: {len(unstrip_data)}")
    
    # 对齐函数
    aligned_results = align_functions(strip_data, unstrip_data)
    
    # 保存结果
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(aligned_results, f, indent=4, ensure_ascii=False)
    
    print(f"[✓] Saved aligned results to: {output_file}")
    print(f"[✓] Total aligned functions: {len(aligned_results)}")
    
    return True


def find_file_pairs(strip_dir, unstrip_dir):
    """
    在 strip 和 unstrip 目录中查找对应的文件对
    
    Args:
        strip_dir: strip 目录
        unstrip_dir: unstrip 目录
        
    Returns:
        list: 文件对列表 [(strip_file, unstrip_file, relative_path), ...]
    """
    file_pairs = []
    strip_path = Path(strip_dir)
    unstrip_path = Path(unstrip_dir)
    
    # 遍历 strip 目录中的所有 JSON 文件
    for strip_file in strip_path.rglob('*.json'):
        # 计算相对路径
        relative_path = strip_file.relative_to(strip_path)
        
        # 构建对应的 unstrip 文件路径
        unstrip_file = unstrip_path / relative_path
        
        # 检查 unstrip 文件是否存在
        if unstrip_file.exists():
            file_pairs.append((str(strip_file), str(unstrip_file), str(relative_path)))
        else:
            print(f"[!] Warning: No matching unstrip file for {relative_path}")
    
    return file_pairs


def main():
    parser = argparse.ArgumentParser(
        description="对齐 strip 和 unstrip 版本的反编译结果"
    )
    parser.add_argument(
        '--strip_dir',
        required=True,
        help="strip 目录路径（例如：output/decompile/strip）"
    )
    parser.add_argument(
        '--unstrip_dir',
        required=True,
        help="unstrip 目录路径（例如：output/decompile/unstrip）"
    )
    parser.add_argument(
        '--output_dir',
        required=True,
        help="输出目录路径"
    )
    
    args = parser.parse_args()
    
    # 检查输入目录
    if not os.path.exists(args.strip_dir):
        print(f"[!] Error: Strip directory not found: {args.strip_dir}")
        return
    
    if not os.path.exists(args.unstrip_dir):
        print(f"[!] Error: Unstrip directory not found: {args.unstrip_dir}")
        return
    
    print("=" * 60)
    print("Function Alignment Tool")
    print("=" * 60)
    print(f"Strip dir: {args.strip_dir}")
    print(f"Unstrip dir: {args.unstrip_dir}")
    print(f"Output dir: {args.output_dir}")
    
    # 查找所有文件对
    print(f"\n[*] Searching for file pairs...")
    file_pairs = find_file_pairs(args.strip_dir, args.unstrip_dir)
    
    if not file_pairs:
        print("[!] No file pairs found")
        return
    
    print(f"[✓] Found {len(file_pairs)} file pair(s)")
    
    # 处理每一对文件
    success_count = 0
    failed_count = 0
    
    for strip_file, unstrip_file, relative_path in file_pairs:
        # 构建输出文件路径（保持相同的目录结构）
        output_file = os.path.join(args.output_dir, relative_path)
        
        try:
            if process_file_pair(strip_file, unstrip_file, output_file):
                success_count += 1
            else:
                failed_count += 1
        except Exception as e:
            print(f"[!] Error processing {relative_path}: {e}")
            failed_count += 1
    
    # 打印统计信息
    print("\n" + "=" * 60)
    print("Alignment Summary")
    print("=" * 60)
    print(f"Total file pairs: {len(file_pairs)}")
    print(f"Success: {success_count}")
    print(f"Failed: {failed_count}")
    print("=" * 60)


if __name__ == "__main__":
    main()
