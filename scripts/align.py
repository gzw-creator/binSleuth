#!/usr/bin/env python3
import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm


def load_json_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[!] Error loading {file_path}: {e}")
        return {}


def align_functions(strip_data, unstrip_data):
    aligned_results = []
    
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
                'func_name': func_name, 
                'strip_name': strip_name,
                'strip_code': strip_code,
                'unstrip_code': unstrip_code,
                'address': start_addr
            })
            
            matched_count += 1
        else:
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
    
    aligned_results = align_functions(strip_data, unstrip_data)
    
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(aligned_results, f, indent=4, ensure_ascii=False)
    
    print(f"[✓] Saved aligned results to: {output_file}")
    print(f"[✓] Total aligned functions: {len(aligned_results)}")
    
    return True


def find_file_pairs(strip_dir, unstrip_dir):

    file_pairs = []
    strip_path = Path(strip_dir)
    unstrip_path = Path(unstrip_dir)
    
    for strip_file in strip_path.rglob('*.json'):
        relative_path = strip_file.relative_to(strip_path)
        
        # 处理文件名中的 strip_ 前缀
        # 如果文件名以 strip_ 开头，尝试匹配 unstrip_ 开头的文件
        filename = relative_path.name
        if filename.startswith('strip_'):
            # 移除 strip_ 前缀，查找对应的 unstrip_ 文件
            base_name = filename[6:]  # 移除 'strip_'
            unstrip_filename = 'unstrip_' + base_name
            unstrip_relative = relative_path.parent / unstrip_filename
            unstrip_file = unstrip_path / unstrip_relative
        else:
            # 如果没有前缀，直接匹配
            unstrip_file = unstrip_path / relative_path
        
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
        '-s','--strip_dir',
        required=True,
        help="strip 目录路径（例如：output/decompile/strip）"
    )
    parser.add_argument(
        '-u','--unstrip_dir',
        required=True,
        help="unstrip 目录路径（例如：output/decompile/unstrip）"
    )
    parser.add_argument(
        '-o','--output_dir',
        required=True,
        help="输出目录路径"
    )
    
    args = parser.parse_args()
    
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
    
    print(f"\n[*] Searching for file pairs...")
    file_pairs = find_file_pairs(args.strip_dir, args.unstrip_dir)
    
    if not file_pairs:
        print("[!] No file pairs found")
        return
    
    print(f"[✓] Found {len(file_pairs)} file pair(s)")
    
    # 处理每一对文件
    success_count = 0
    failed_count = 0

    for strip_file, unstrip_file, relative_path in tqdm(file_pairs, desc="Aligning", unit="file"):
        output_file = os.path.join(args.output_dir, relative_path)
        
        try:
            if process_file_pair(strip_file, unstrip_file, output_file):
                success_count += 1
            else:
                failed_count += 1
        except Exception as e:
            print(f"[!] Error processing {relative_path}: {e}")
            failed_count += 1


if __name__ == "__main__":
    main()
