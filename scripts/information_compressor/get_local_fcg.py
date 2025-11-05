import sys
import os
import json
import argparse
from typing import Dict, List, Set, Tuple

# 添加 anchor_selector 到 Python 路径（必须在导入 info_calc 之前）
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'anchor_selector'))

# 现在可以导入 info_calc
from info_calc import get_functions_in_text_like_seg

try:
    import idapro
    import idaapi
    import idautils
    import ida_funcs
    import ida_frame
    import ida_hexrays
    import idc
    import ida_name
    import ida_auto
    import ida_loader
    import ida_xref
    import ida_lines
    import networkx as nx
    IDA_AVAILABLE = True
except ImportError:
    IDA_AVAILABLE = False
    print("[!] IDA modules not available. This script must be run through idapro.")

class DataFlowFCG:
    
    def __init__(self, func_ea):
        self.func_ea = func_ea
        self.func = ida_funcs.get_func(func_ea)
        self.graph = nx.DiGraph()
        self.variables = {}  # 变量信息
        self.parameters = {}  # 参数信息
        self.pseudocode_cache = {}  # 缓存反编译代码
    
    def get_function_variables(self) -> Dict:
        if not self.func:
            return {}
        
        variables = {}
        
        try:
            # 尝试使用 Hex-Rays 反编译来获取变量信息
            cfunc = ida_hexrays.decompile(self.func_ea)
            if cfunc:
                # 从反编译结果中获取局部变量
                lvars = cfunc.lvars
                for lvar in lvars:
                    var_name = lvar.name
                    # 判断是参数还是局部变量
                    if lvar.is_arg_var:
                        var_type = 'param'
                        self.parameters[var_name] = {
                            'name': var_name,
                            'type': var_type,
                            'width': lvar.width
                        }
                    else:
                        var_type = 'local'
                    
                    variables[var_name] = {
                        'name': var_name,
                        'type': var_type,
                        'width': lvar.width
                    }
        except:
            # 如果 Hex-Rays 失败，尝试使用 ida_frame API
            try:
                # 获取函数的栈帧
                frame_id = idc.get_frame_id(self.func_ea)
                if frame_id != idc.BADADDR:
                    frame_size = idc.get_struc_size(frame_id)
                    
                    # 遍历栈帧成员
                    offset = 0
                    while offset < frame_size:
                        member_name = idc.get_member_name(frame_id, offset)
                        if member_name:
                            member_size = idc.get_member_size(frame_id, offset)
                            
                            # 判断是参数还是局部变量（基于偏移）
                            # 在 x86_64 中，正偏移通常是参数，负偏移是局部变量
                            if offset >= 0:
                                var_type = 'param'
                                self.parameters[member_name] = {
                                    'offset': offset,
                                    'size': member_size,
                                    'name': member_name
                                }
                            else:
                                var_type = 'local'
                            
                            variables[member_name] = {
                                'offset': offset,
                                'size': member_size,
                                'type': var_type,
                                'name': member_name
                            }
                        
                        # 移动到下一个成员
                        next_offset = idc.get_next_offset(frame_id, offset)
                        if next_offset == idc.BADADDR or next_offset <= offset:
                            break
                        offset = next_offset
            except Exception as e:
                print(f"[!] Warning: Failed to get frame variables: {e}")
                
        self.variables = variables
        return variables
    
    def get_function_calls(self) -> List[Tuple[int, int]]:
        """获取函数中的所有调用指令"""
        calls = []
        
        for head in idautils.FuncItems(self.func_ea):
            if idc.print_insn_mnem(head) in ['call', 'bl', 'blx', 'jal']:
                # 获取调用目标
                for xref in idautils.XrefsFrom(head, 0):
                    if xref.type in [ida_xref.fl_CN, ida_xref.fl_CF]:
                        calls.append((head, xref.to))
                        
        return calls
    
    def analyze_call_arguments(self, call_ea: int) -> List[str]:
        """分析调用指令使用的参数/变量"""
        used_vars = []
        
        try:
            # 尝试使用 Hex-Rays 反编译
            cfunc = ida_hexrays.decompile(self.func_ea)
            if cfunc:
                # 遍历反编译代码的树形结构，找到目标调用点
                class CallVisitor(ida_hexrays.ctree_visitor_t):
                    def __init__(self, target_ea, variables):
                        ida_hexrays.ctree_visitor_t.__init__(self, ida_hexrays.CV_FAST)
                        self.target_ea = target_ea
                        self.variables = variables
                        self.used_vars = []
                        self.found_call = False
                        self.in_target_call = False
                    
                    def visit_expr(self, expr):
                        # 找到目标调用表达式
                        if expr.ea == self.target_ea and expr.op == ida_hexrays.cot_call:
                            self.found_call = True
                            self.in_target_call = True
                            
                            # 只分析这个调用的参数
                            call_args = expr.a  # 参数列表（carglist_t）
                            for i in range(call_args.size()):
                                arg = call_args.at(i)
                                self._extract_vars_from_arg(arg)
                            
                            self.in_target_call = False
                            # 找到后不再继续遍历
                            return 1
                        
                        return 0
                    
                    def _extract_vars_from_arg(self, expr):
                        """递归提取参数表达式中的所有变量"""
                        if expr.op == ida_hexrays.cot_var:
                            # 变量引用
                            lvar = expr.v.getv()
                            if lvar and lvar.name in self.variables:
                                self.used_vars.append(lvar.name)
                        
                        elif expr.op == ida_hexrays.cot_ref:
                            # 取地址 &var
                            self._extract_vars_from_arg(expr.x)
                        
                        elif expr.op == ida_hexrays.cot_ptr:
                            # 解引用 *ptr
                            self._extract_vars_from_arg(expr.x)
                        
                        elif expr.op == ida_hexrays.cot_cast:
                            # 类型转换
                            self._extract_vars_from_arg(expr.x)
                        
                        elif expr.op in [ida_hexrays.cot_add, ida_hexrays.cot_sub, 
                                        ida_hexrays.cot_mul, ida_hexrays.cot_idx]:
                            # 二元运算（包括数组索引）
                            self._extract_vars_from_arg(expr.x)
                            self._extract_vars_from_arg(expr.y)
                        
                        elif expr.op == ida_hexrays.cot_call:
                            # 嵌套调用，分析其参数
                            call_args = expr.a
                            for i in range(call_args.size()):
                                self._extract_vars_from_arg(call_args.at(i))
                
                visitor = CallVisitor(call_ea, self.variables)
                visitor.apply_to(cfunc.body, None)
                
                if visitor.found_call:
                    used_vars = list(set(visitor.used_vars))  # 去重
                else:
                    # 如果没找到调用点（可能地址不匹配），回退到指令级分析
                    used_vars = self._analyze_call_args_from_insn(call_ea)
                    
        except Exception as e:
            # 如果反编译失败，使用指令级分析
            used_vars = self._analyze_call_args_from_insn(call_ea)
        
        return used_vars
    
    def _extract_var_from_expr(self, expr) -> str:
        """从表达式中提取变量名"""
        try:
            if expr.op == ida_hexrays.cot_var:
                lvar = expr.v.getv()
                return lvar.name if lvar else None
        except:
            pass
        return None
    
    def _analyze_call_args_from_insn(self, call_ea: int) -> List[str]:
        """从指令级别分析调用参数（备用方案）"""
        used_vars = []
        
        # x86_64 调用约定：
        # 参数通过 rdi, rsi, rdx, rcx, r8, r9 传递（前6个）
        # 超过6个的参数通过栈传递
        
        # ARM 调用约定：
        # 参数通过 r0-r3 传递（前4个）
        # 超过4个的参数通过栈传递
        
        # 向前扫描指令，查找参数准备
        ea = call_ea
        param_regs_x64 = ['rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9', 
                          'edi', 'esi', 'edx', 'ecx']
        param_regs_arm = ['r0', 'r1', 'r2', 'r3']
        
        # 向前查看最多20条指令
        for _ in range(20):
            ea = idc.prev_head(ea)
            if ea == idc.BADADDR:
                break
            
            mnem = idc.print_insn_mnem(ea)
            
            # 如果遇到另一个调用或跳转，停止
            if mnem in ['call', 'jmp', 'ret', 'bl', 'blx', 'b']:
                break
            
            # 检查是否是参数准备指令
            if mnem in ['mov', 'lea', 'movzx', 'movsx']:
                # 获取目标寄存器
                dst_op = idc.print_operand(ea, 0)
                src_op = idc.print_operand(ea, 1)
                
                # 检查目标是否是参数寄存器
                is_param_reg = any(reg in dst_op for reg in param_regs_x64 + param_regs_arm)
                
                if is_param_reg:
                    # 分析源操作数，查找变量引用
                    for var_name, var_info in self.variables.items():
                        if var_name in src_op:
                            used_vars.append(var_name)
                            break
                        # 检查栈偏移
                        if 'offset' in var_info:
                            offset_str = f"[rbp{var_info['offset']:+d}]"
                            if offset_str in src_op.replace(' ', ''):
                                used_vars.append(var_name)
                                break
            
            elif mnem == 'push':
                # 栈传参
                op_str = idc.print_operand(ea, 0)
                for var_name in self.variables:
                    if var_name in op_str:
                        used_vars.append(var_name)
                        break
        
        return list(set(used_vars))  # 去重
    
    def get_pseudocode(self, func_ea: int) -> str:
        """获取函数的反编译伪代码"""
        if func_ea in self.pseudocode_cache:
            return self.pseudocode_cache[func_ea]
        
        try:
            cfunc = ida_hexrays.decompile(func_ea)
            if cfunc:
                lines = []
                for line in cfunc.get_pseudocode():
                    # 移除颜色标签
                    clean_line = ida_lines.tag_remove(line.line).rstrip()
                    if clean_line:
                        lines.append(clean_line)
                code = '\n'.join(lines)
                self.pseudocode_cache[func_ea] = code
                return code
        except:
            pass
        
        return ""
    
    def build_dataflow_fcg(self) -> nx.DiGraph:
        """构建数据流导向的局部FCG图"""
        # 获取变量和参数
        self.get_function_variables()
        
        # 添加当前函数节点
        func_name = ida_name.get_ea_name(self.func_ea)
        pseudocode = self.get_pseudocode(self.func_ea)
        
        self.graph.add_node(
            self.func_ea,
            name=func_name,
            type='focus',
            pseudocode=pseudocode
        )
        
        # 获取所有调用
        calls = self.get_function_calls()
        
        # 分析每个调用的数据流
        for call_ea, callee_ea in calls:
            callee_name = ida_name.get_ea_name(callee_ea)
            
            # 分析这个调用使用了哪些变量
            used_vars = self.analyze_call_arguments(call_ea)
            
            # 只有当有数据流变量时才添加节点和边
            if used_vars:
                # 添加 callee 节点（带伪代码）
                if not self.graph.has_node(callee_ea):
                    callee_pseudocode = self.get_pseudocode(callee_ea)
                    self.graph.add_node(
                        callee_ea,
                        name=callee_name,
                        type='callee',
                        pseudocode=callee_pseudocode
                    )
                
                # 添加边，包含数据流信息
                self.graph.add_edge(
                    self.func_ea,
                    callee_ea,
                    call_site=hex(call_ea),
                    dataflow_vars=used_vars,
                    edge_type='call'
                )
        
        # 分析 callers（谁调用了当前函数）
        for xref in idautils.XrefsTo(self.func_ea, 0):
            if xref.type in [ida_xref.fl_CN, ida_xref.fl_CF]:
                caller_func = ida_funcs.get_func(xref.frm)
                if caller_func:
                    caller_ea = caller_func.start_ea
                    caller_name = ida_name.get_ea_name(caller_ea)
                    
                    # 尝试分析 caller 传递的参数
                    passed_vars = self._analyze_caller_args(xref.frm, caller_ea)
                    
                    # 只有当有数据流变量时才添加节点和边
                    if passed_vars:
                        # 添加 caller 节点（带伪代码）
                        if not self.graph.has_node(caller_ea):
                            caller_pseudocode = self.get_pseudocode(caller_ea)
                            self.graph.add_node(
                                caller_ea,
                                name=caller_name,
                                type='caller',
                                pseudocode=caller_pseudocode
                            )
                        
                        self.graph.add_edge(
                            caller_ea,
                            self.func_ea,
                            call_site=hex(xref.frm),
                            dataflow_vars=passed_vars,
                            edge_type='caller'
                        )
        
        return self.graph
    
    def _analyze_caller_args(self, call_site: int, caller_ea: int) -> List[str]:
        """分析caller传递给当前函数的参数"""
        passed_vars = []
        
        try:
            # 创建临时的数据流分析器
            temp_analyzer = DataFlowFCG(caller_ea)
            temp_analyzer.get_function_variables()
            
            # 分析调用点的参数
            passed_vars = temp_analyzer._analyze_call_args_from_insn(call_site)
        except Exception as e:
            # 静默失败
            pass
        
        return passed_vars
    
    def export_graph(self, output_format='dict') -> Dict:
        """导出图结构（简洁版）"""
        if output_format == 'dict':
            return {
                'nodes': [
                    {
                        'address': hex(node),
                        'name': self.graph.nodes[node]['name'],
                        'type': self.graph.nodes[node]['type'],
                        'pseudocode': self.graph.nodes[node].get('pseudocode', '')
                    }
                    for node in self.graph.nodes()
                ],
                'edges': [
                    {
                        'source': hex(u),
                        'source_name': self.graph.nodes[u]['name'],
                        'target': hex(v),
                        'target_name': self.graph.nodes[v]['name'],
                        'call_site': self.graph.edges[u, v]['call_site'],
                        'dataflow_vars': self.graph.edges[u, v]['dataflow_vars']
                    }
                    for u, v in self.graph.edges()
                ]
            }
        return self.graph


def get_dataflow_fcg(func_ea: int) -> nx.DiGraph:
    """
    给定函数地址，构建基于数据流的局部FCG图
    
    Args:
        func_ea: 函数起始地址
        
    Returns:
        NetworkX DiGraph 对象，包含数据流信息
    """
    analyzer = DataFlowFCG(func_ea)
    return analyzer.build_dataflow_fcg()


def print_dataflow_info(func_ea: int):
    """打印数据流FCG信息"""
    analyzer = DataFlowFCG(func_ea)
    graph = analyzer.build_dataflow_fcg()
    
    print(f"Function: {ida_name.get_ea_name(func_ea)} @ {hex(func_ea)}")
    print(f"\nVariables and Parameters:")
    for var_name, var_info in analyzer.variables.items():
        print(f"  {var_name}: {var_info}")
    
    print(f"\nDataflow FCG:")
    print(f"  Nodes: {graph.number_of_nodes()}")
    print(f"  Edges: {graph.number_of_edges()}")
    
    # 遍历图中的所有边（函数调用关系）
    # u: 源节点（调用方函数地址）
    # v: 目标节点（被调用方函数地址）
    # data: 边的属性字典，包含数据流信息
    for u, v, data in graph.edges(data=True):
        # 获取源函数名（调用方）
        u_name = graph.nodes[u]['name']
        # 获取目标函数名（被调用方）
        v_name = graph.nodes[v]['name']
        # 获取传递的变量列表（哪些变量从 u 传递到 v）
        vars_flow = data.get('dataflow_vars', [])
        # 打印：函数A -> 函数B: [传递的变量列表]
        print(f"  {u_name} -> {v_name}: {vars_flow}")
    
    return graph


def analyze_binary_dataflow(binary_path, output_dir=None):
    """
    分析二进制文件的数据流FCG
    
    Args:
        binary_path: 二进制文件路径
        output_dir: 输出目录，默认为 /home/zzw/Desktop/binSleuth/output
    """
    if not IDA_AVAILABLE:
        print("[!] Error: IDA modules not available")
        return
    
    if output_dir is None:
        output_dir = "/home/zzw/Desktop/binSleuth/output/dataflow_analysis/"
    
    os.makedirs(output_dir, exist_ok=True)
    db_opened = False
    
    try:
        print(f"[*] Opening binary: {binary_path}")
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        print("[*] Waiting for auto-analysis to complete...")
        ida_auto.auto_wait()
        
        # 获取所有文本段的函数
        print("[*] Getting all functions in text segment...")
        all_funcs = get_functions_in_text_like_seg()
        print(f"[*] Found {len(all_funcs)} functions in text segment")
        
        # 统计信息
        total_funcs = len(all_funcs)
        success_count = 0
        failed_count = 0
        no_dataflow_count = 0
        
        # 遍历每个函数
        for idx, func_ea in enumerate(all_funcs, 1):
            func = ida_funcs.get_func(func_ea)
            if not func:
                print(f"[!] [{idx}/{total_funcs}] Failed to get function at {hex(func_ea)}")
                failed_count += 1
                continue
            
            func_name = ida_name.get_ea_name(func_ea)
            print(f"\n[*] [{idx}/{total_funcs}] Analyzing function: {func_name} @ {hex(func_ea)}")
            
            try:
                # 构建并导出图数据
                analyzer = DataFlowFCG(func_ea)
                analyzer.build_dataflow_fcg()
                
                # 检查是否有数据流边
                if analyzer.graph.number_of_edges() == 0:
                    print(f"    [Skip] No dataflow edges found")
                    no_dataflow_count += 1
                    continue
                
                graph_data = analyzer.export_graph(output_format='dict')
                
                # 生成输出文件名
                output_file = os.path.join(output_dir, f"dataflow_fcg_{func_name}_{hex(func_ea)}.json")
                
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(graph_data, f, indent=2, ensure_ascii=False)
                
                print(f"    [✓] Saved to: {os.path.basename(output_file)}")
                print(f"        Nodes: {len(graph_data['nodes'])}, Edges: {len(graph_data['edges'])}, "
                      f"Vars: {len(analyzer.variables)}, Params: {len(analyzer.parameters)}")
                success_count += 1
                
            except Exception as e:
                print(f"    [!] Error analyzing function: {str(e)}")
                failed_count += 1
                continue
        
        # 输出统计信息
        print(f"\n{'='*60}")
        print("Analysis Summary")
        print(f"{'='*60}")
        print(f"Total functions:        {total_funcs}")
        print(f"Successfully analyzed:  {success_count}")
        print(f"No dataflow (skipped):  {no_dataflow_count}")
        print(f"Failed:                 {failed_count}")
        print(f"Output directory:       {output_dir}")
        print(f"{'='*60}")
    
    except Exception as e:
        print(f"[!] Error: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        if db_opened:
            print("\n[*] Closing database...")
            idapro.close_database()
            print("[✓] Database closed")


def main():
    """主函数 - 命令行入口"""
    parser = argparse.ArgumentParser(
        description="基于数据流的局部FCG分析工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        示例用法:
        python3 get_graph.py /path/to/binary
        python3 get_graph.py /path/to/binary -o /path/to/output
        """
    )
    
    parser.add_argument(
        'binary_path',
        type=str,
        help="二进制文件路径"
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default="/home/zzw/Desktop/binSleuth/output/dataflow_analysis/",
        help="输出目录 (默认: /home/zzw/Desktop/binSleuth/output)"
    )
    
    args = parser.parse_args()
    
    # 验证二进制文件存在
    if not os.path.exists(args.binary_path):
        print(f"[!] Error: Binary file not found: {args.binary_path}")
        sys.exit(1)
    
    print("=" * 60)
    print(f"Binary: {args.binary_path}")
    print(f"Output: {args.output}")
    print("=" * 60)
    
    analyze_binary_dataflow(args.binary_path, args.output)
    
    print("\n" + "=" * 60)
    print("[✓] Analysis completed successfully!")
    print("=" * 60)


# 使用示例
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # 命令行模式
        main()
    else:
        # IDA 内部运行模式（兼容旧代码）
        if IDA_AVAILABLE:
            binary_path = "/home/zzw/Desktop/binSleuth/binary/x86_64/O0/units-2.22/units"
            analyze_binary_dataflow(binary_path)
        else:
            print("[!] Please provide binary path as argument:")
            print("    python3 get_graph.py /path/to/binary")

