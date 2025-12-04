#!/usr/bin/env python3
import os
from openai import OpenAI


class LLMClient:    
    def __init__(self, api_key=None, base_url=None, model=None):

        self.api_key = api_key or os.environ.get(
            "DEEPSEEK_API_KEY",
            "6e46dca4b5e3f103e5731110fde9e2021154637c7e16de31bb344d63de828ef1"
        )
        self.base_url = base_url or "https://uni-api.cstcloud.cn/v1"
        self.model = model or "deepseek-v3:671b"
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
    
    def generate_function_name(self, decompiled_code, original_name, 
                             dataflow_context=None, variable_snippets=None):
        """
        基于反编译代码和上下文生成函数名
        
        Args:
            decompiled_code: 反编译的代码
            original_name: 原始函数名
            dataflow_context: 数据流上下文（可选）
            variable_snippets: 变量代码片段（可选）
        
        Returns:
            str: 建议的函数名，失败返回 None
        """
        use_context = dataflow_context is not None or variable_snippets is not None
        
        if use_context:
            prompt = self._build_context_prompt(
                decompiled_code, original_name, 
                dataflow_context, variable_snippets
            )
        else:
            prompt = self._build_basic_prompt(decompiled_code, original_name)
        
        try:
            system_message = (
                "You are an expert reverse engineer specializing in binary analysis "
                "and function recovery. You understand compiler transformations and "
                "can infer high-level semantics from low-level patterns."
            )
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=50
            )
            
            suggested_name = response.choices[0].message.content.strip()
            suggested_name = suggested_name.replace('`', '').replace('"', '').replace("'", "")
            suggested_name = suggested_name.strip()
            
            if not suggested_name or suggested_name == original_name:
                return None
            
            return suggested_name
            
        except Exception as e:
            return None
    
    def _build_context_prompt(self, decompiled_code, original_name, 
                             dataflow_context, variable_snippets):
        """构建带上下文的 prompt"""
        context_section = ""
        if dataflow_context:
            context_str = self._format_dataflow_context(dataflow_context)
            context_section = f"""

**Dataflow Context:**
{context_str}

Note: depth=1 are direct connections, depth=2 are indirect connections (one level away). Indentation shows call hierarchy.
"""
        
        variable_section = ""
        if variable_snippets:
            var_snippet_str = self._format_variable_snippets(variable_snippets)
            variable_section = f"""

**Variable Flow Patterns:**
{var_snippet_str}

Note: → shows callee direction (data flows into called functions), ← shows caller direction (data flows from calling functions).
"""
        
        return f"""You are an expert reverse engineer analyzing stripped binary code. Suggest a meaningful function name based on the provided information.

**Context:** This is decompiled code from a stripped binary. Variable names (v1, v2, a1, a2) are synthetic, reflecting register/stack allocation. The code may contain compiler optimization artifacts.

**Original function name:** {original_name}
{context_section}{variable_section}
**Decompiled code:**
```c
{decompiled_code}
```

**Analysis Strategy:**

1. **Binary Code Patterns:** Look for system calls, library functions, string operations, memory management, data parsing, and protocol handling patterns.

2. **Dataflow Context Analysis:**
   - **depth=1 (direct):** If target calls `parse_*` → likely parser coordinator; calls `validate_*` → validation; called by `init_*` → initialization component
   - **depth=2 (indirect):** Reveals broader functional module (network, file I/O, crypto, etc.)
   - **Function name patterns:** Similar prefixes/suffixes indicate related functionality

3. **Variable Propagation:** Track data transformation chains (input → processing → output). Variables flowing through multiple functions reveal the function's role in data processing.

**Naming Rules:**
- Use snake_case format (e.g., `parse_network_packet`)
- 1-4 words, concise but descriptive
- Focus on WHAT not HOW the function does in program
- Consider call hierarchy position
- Avoid overly generic names unless truly generic

**Output:** Function name ONLY (no quotes, backticks, or explanation).

**Function name:**"""
    
    def _build_basic_prompt(self, decompiled_code, original_name):
        """构建基础 prompt（无上下文）"""
        return f"""You are an expert reverse engineer analyzing stripped binary code. Suggest a meaningful function name based on the decompiled pseudocode.

**Context:** This is decompiled code from a stripped binary. Variable names (v1, v2, a1, a2) are synthetic, reflecting register/stack allocation.

**Original function name:** {original_name}

**Decompiled code:**
```c
{decompiled_code}
```

**Analysis Strategy:**

1. **Code Pattern Recognition:** Identify the primary operation by looking for:
   - System calls (open, read, write, socket, etc.) → I/O operations
   - Memory operations (malloc, free, memcpy) → memory management
   - String operations (strcmp, strlen, strcpy) → string processing
   - Math operations (calculation patterns) → computation functions
   - Control flow patterns (loops, conditionals) → logic handlers

2. **Function Structure:** Analyze the overall structure:
   - Input validation at the start → validator
   - Resource allocation/deallocation → init/cleanup functions
   - Data transformation loops → parser/converter
   - Error handling patterns → wrapper/handler
   - Return value patterns → getter/checker

3. **Library Function Usage:** Called library functions often reveal purpose:
   - printf/sprintf → output/formatting
   - fopen/fread → file operations
   - socket/send/recv → network operations
   - encrypt/decrypt patterns → crypto functions

**Naming Rules:**
- Use snake_case format (e.g., `validate_input`)
- 1-4 words maximum, be concise
- Focus on the PRIMARY action/purpose
- Use common verb prefixes: get, set, check, validate, parse, convert, init, cleanup, handle, process
- Avoid generic names like `function1` or `process_data` unless truly generic

**Output:** Function name ONLY (no quotes, backticks, or explanation).

**Function name:**"""
    
    @staticmethod
    def _format_dataflow_context(dataflow_context):
        """格式化数据流上下文"""
        if not dataflow_context:
            return "No dataflow context available."
        
        lines = []
        
        callee_funcs = dataflow_context.get('callee_funcs', [])
        callee_funcs = [f for f in callee_funcs if f['depth'] > 0 and not f['name'].startswith('sub_')]
        
        if callee_funcs:
            lines.append("Functions called by this function (callee):")
            for func in callee_funcs:
                indent = '  ' * (func['depth'] - 1)
                lines.append(f"{indent}- {func['name']}")
        
        caller_funcs = dataflow_context.get('caller_funcs', [])
        caller_funcs = [f for f in caller_funcs if not f['name'].startswith('sub_')]
        
        if caller_funcs:
            if lines:
                lines.append("")
            lines.append("Functions that call this function (caller):")
            for func in caller_funcs:
                indent = '  ' * (abs(func['depth']) - 1)
                lines.append(f"{indent}- {func['name']}")
        
        return '\n'.join(lines) if lines else "No dataflow context available."
    
    @staticmethod
    def _format_variable_snippets(snippets_dict):
        """格式化变量代码片段"""
        if not snippets_dict:
            return "No variable code snippets available."
        
        lines = []
        
        for var_name, snippets in sorted(snippets_dict.items()):
            lines.append(f"\nVariable: {var_name}")
            lines.append("-" * 40)
            
            for idx, snippet in enumerate(snippets, 1):
                depth_indicator = "  " * abs(snippet.depth)
                direction = "→" if snippet.depth >= 0 else "←"
                
                code_lines = snippet.code.split('\n')
                if len(code_lines) == 1:
                    lines.append(f"{depth_indicator}{direction} [{snippet.func_name}] {snippet.code}")
                else:
                    lines.append(f"{depth_indicator}{direction} [{snippet.func_name}]")
                    for code_line in code_lines:
                        lines.append(f"{depth_indicator}  {code_line}")
        
        return '\n'.join(lines)
