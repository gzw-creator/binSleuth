#!/usr/bin/env python3
import idapro
import idautils
import idc
import idaapi
import ida_funcs
import ida_lines
import ida_bytes
import ida_segment
from ida_hexrays import decompile, DecompilationFailure

import os
import json
import argparse
import shutil
import tempfile
import subprocess
import concurrent.futures
from tqdm import tqdm
from collections import Counter

STRIP_COMMANDS = {
    'x86_64': 'strip',
    'x86_32': 'strip',
    'arm_32': 'arm-linux-gnueabi-strip',
    'mips_32': 'mips-linux-gnu-strip',
}

def detect_architecture(binary_path):
    try:
        result = subprocess.run(['file', binary_path], 
                              capture_output=True, text=True, timeout=5)
        output = result.stdout.lower()
        
        if 'x86-64' in output or 'x86_64' in output:
            return 'x86_64'
        elif '80386' in output or 'i386' in output or 'x86' in output:
            return 'x86_32'
        elif 'arm' in output and '32-bit' in output:
            return 'arm_32'
        elif 'mips' in output and '32-bit' in output:
            return 'mips_32'
        else:
            return None
    except Exception as e:
        print(f"  ! Warning: Failed to detect architecture: {e}")
        return None


def get_function_assembly(func_ea):
    assembly = []
    func = ida_funcs.get_func(func_ea)
    if not func:
        return assembly
    
    for head_ea in idautils.Heads(func.start_ea, func.end_ea):
        if idc.is_code(idc.get_full_flags(head_ea)):
            # 获取反汇编文本
            disasm = idc.generate_disasm_line(head_ea, 0)
            assembly.append(disasm)
    
    return assembly


def get_function_decompiled_code(func_ea):
    try:
        cfunc = decompile(func_ea)
        if cfunc is None:
            return "Decompilation failed"
        
        # 获取伪代码，去除格式标签
        pseudocode_lines = []
        for sline in cfunc.get_pseudocode():
            line_text = ida_lines.tag_remove(sline.line)
            line_text = line_text.rstrip()
            if line_text:
                pseudocode_lines.append(line_text)
        
        return '\n'.join(pseudocode_lines)
        
    except DecompilationFailure:
        return "Decompilation failed"
    except Exception as e:
        return f"Decompilation error: {str(e)}"


def get_variable_metadata(func_ea):
    var_metadata = {}
    
    try:
        cfunc = decompile(func_ea)
        if cfunc is None:
            return var_metadata
        
        # 获取局部变量（不包括参数）
        for var in cfunc.lvars:
            if not var.is_arg_var:
                var_name = var.name
                var_type = str(var.type())
                
                var_metadata[var_name] = {
                    'type': var_type,
                    'addresses': [],
                    'agg': {
                        'is_enum': False,
                        'is_struct': 'struct' in var_type.lower(),
                        'is_union': 'union' in var_type.lower()
                    }
                }
        
    except Exception as e:
        pass
    
    return var_metadata


def get_args_metadata(func_ea):
    args_metadata = {}
    
    try:
        cfunc = decompile(func_ea)
        if cfunc is None:
            return args_metadata
        
        # 获取函数参数
        for i, var in enumerate(cfunc.lvars):
            if var.is_arg_var:
                var_name = var.name
                var_type = str(var.type())
                
                args_metadata[var_name] = {
                    'type': var_type,
                    'addresses': [],
                    'register': 'N/A',  # IDA doesn't directly expose register info in the same way
                    'count': i,
                    'agg': {
                        'is_enum': False,
                        'is_struct': 'struct' in var_type.lower(),
                        'is_union': 'union' in var_type.lower()
                    }
                }
        
    except Exception as e:
        pass
    
    return args_metadata


def analyze_binary(binary_path, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    output_filename = os.path.basename(binary_path) + '.json'
    output_file_path = os.path.join(output_dir, output_filename)

    db_opened = False
    
    try:
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        res = {}
        
        for seg_idx in range(ida_segment.get_segm_qty()):
            seg = ida_segment.getnseg(seg_idx)
            if seg:
                seg_name = ida_segment.get_segm_name(seg)
                if "text" in seg_name.lower():
                    for func_ea in idautils.Functions(seg.start_ea, seg.end_ea):
                        func_name = idc.get_func_name(func_ea)
                        func = ida_funcs.get_func(func_ea)
                        
                        if not func:
                            continue
                        
                        # assembly = get_function_assembly(func_ea)
                        
                        decompiled_code = get_function_decompiled_code(func_ea)
                        
                        # var_metadata = get_variable_metadata(func_ea)
                        
                        # args_metadata = get_args_metadata(func_ea)
                        
                        res[func_name] = {
                            "decomp_code": decompiled_code,
                            'function_address': {
                                'start': hex(func.start_ea),
                                'end': hex(func.end_ea),
                            }
                        }
        
        with open(output_file_path, 'w') as f:
            json.dump(res, f, indent=4)
        
        print(f"✓ Successfully analyzed: {binary_path}")
        return True
        
    except Exception as e:
        error_type = type(e).__name__
        print(f"✗ Error analyzing {binary_path}: {error_type}: {str(e)}")
        return False
    
    finally:
        if db_opened:
            try:
                idapro.close_database()
            except Exception as e:
                print(f"  ! Warning: Error closing database: {e}")


def analyze_file_worker(args):
    binary_file_path, unstrip_output_dir, strip_output_dir = args
    result = {
        "file": binary_file_path,
        "unstrip_success": 0,
        "unstrip_failed": 0,
        "strip_success": 0,
        "strip_failed": 0
    }
    
    # 使用临时目录处理所有分析，避免污染原始文件目录
    with tempfile.TemporaryDirectory() as temp_dir:
        # 1. 分析 unstripped 版本（在临时目录中）
        temp_unstrip_path = os.path.join(temp_dir, 'unstrip_' + os.path.basename(binary_file_path))
        shutil.copy2(binary_file_path, temp_unstrip_path)
        
        if analyze_binary(temp_unstrip_path, unstrip_output_dir):
            result["unstrip_success"] = 1
            
            # 2. 创建 stripped 版本并分析（在临时目录中）
            temp_strip_path = os.path.join(temp_dir, 'strip_' + os.path.basename(binary_file_path))
            shutil.copy2(binary_file_path, temp_strip_path)
            
            arch = detect_architecture(binary_file_path)
            if arch is None:
                result["strip_failed"] = 1
            else:
                strip_cmd = STRIP_COMMANDS.get(arch, 'strip')
                try:
                    proc = subprocess.run([strip_cmd, '-s', temp_strip_path],
                                         capture_output=True, text=True, timeout=30)
                    if proc.returncode == 0:
                        if analyze_binary(temp_strip_path, strip_output_dir):
                            result["strip_success"] = 1
                        else:
                            result["strip_failed"] = 1
                    else:
                        result["strip_failed"] = 1
                except Exception:
                    result["strip_failed"] = 1
        else:
            result["unstrip_failed"] = 1
    
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用 IDA Pro 反编译二进制文件并提取函数信息")
    parser.add_argument('-i','--binary_path', required=True, help="二进制文件或目录路径")
    parser.add_argument('-o','--output_dir', required=True, help="输出 JSON 文件的目录")
    
    args = parser.parse_args()

    # 统计计数器
    total_files = 0
    unstrip_success = 0
    unstrip_failed = 0
    strip_success = 0
    strip_failed = 0

    if os.path.isdir(args.binary_path):
        file_args = []
        for root, _, files in os.walk(args.binary_path):
            for file in files:
                binary_file_path = os.path.join(root, file)
                relative_path = os.path.relpath(root, args.binary_path)
                if relative_path == '.':
                    unstrip_output_dir = os.path.join(args.output_dir, 'unstrip')
                    strip_output_dir = os.path.join(args.output_dir, 'strip')
                else:
                    unstrip_output_dir = os.path.join(args.output_dir, 'unstrip', relative_path)
                    strip_output_dir = os.path.join(args.output_dir, 'strip', relative_path)
                file_args.append((binary_file_path, unstrip_output_dir, strip_output_dir))
        total_files = len(file_args)
        stats = Counter()
        print(f"\nTotal files to process: {total_files}")

        # ====== 串行分析，避免IDA崩溃 ======
        for args_tuple in tqdm(file_args, total=total_files, desc="Analyzing"):
            res = analyze_file_worker(args_tuple)
            stats["unstrip_success"] += res["unstrip_success"]
            stats["unstrip_failed"] += res["unstrip_failed"]
            stats["strip_success"] += res["strip_success"]
            stats["strip_failed"] += res["strip_failed"]
        unstrip_success = stats["unstrip_success"]
        unstrip_failed = stats["unstrip_failed"]
        strip_success = stats["strip_success"]
        strip_failed = stats["strip_failed"]
    else:
        # 单个文件
        total_files = 1
        binary_file_path = args.binary_path
        unstrip_output_dir = os.path.join(args.output_dir, 'unstrip')
        strip_output_dir = os.path.join(args.output_dir, 'strip')
        
        print(f"Processing: {binary_file_path}")
        
        # 使用临时目录处理单个文件
        with tempfile.TemporaryDirectory() as temp_dir:
            # 1. 分析 unstripped 版本
            print(f"  → Analyzing unstripped version...")
            temp_unstrip_path = os.path.join(temp_dir, 'unstrip_' + os.path.basename(binary_file_path))
            shutil.copy2(binary_file_path, temp_unstrip_path)
            
            if analyze_binary(temp_unstrip_path, unstrip_output_dir):
                unstrip_success = 1
                
                # 2. 创建并分析 stripped 版本
                temp_strip_path = os.path.join(temp_dir, 'strip_' + os.path.basename(binary_file_path))
                shutil.copy2(binary_file_path, temp_strip_path)
                
                arch = detect_architecture(binary_file_path)
                if arch is None:
                    print(f"  ✗ Cannot detect architecture, skipping strip")
                    strip_failed = 1
                else:
                    strip_cmd = STRIP_COMMANDS.get(arch, 'strip')
                    print(f"  → Stripping symbols (arch: {arch}, using: {strip_cmd})...")
                    
                    result = subprocess.run([strip_cmd, '-s', temp_strip_path], 
                                          capture_output=True, text=True, timeout=30)
                    
                    if result.returncode == 0:
                        print(f"  → Analyzing stripped version...")
                        if analyze_binary(temp_strip_path, strip_output_dir):
                            strip_success = 1
                        else:
                            strip_failed = 1
                    else:
                        print(f"  ✗ Strip failed: {result.stderr}")
                        strip_failed = 1
            else:
                unstrip_failed = 1
    
    # 打印统计信息
    print("\n" + "="*60)
    print(f"Analysis Summary:")
    print(f"  Total files processed: {total_files}")
    print(f"  Unstripped - Success: {unstrip_success}, Failed: {unstrip_failed}")
    print(f"  Stripped   - Success: {strip_success}, Failed: {strip_failed}")
    print("="*60)
