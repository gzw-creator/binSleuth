import math
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception:
    AutoTokenizer = None
    AutoModelForCausalLM = None
    torch = None


@dataclass
class SnippetUnit:
    text: str          # 单个候选片段的纯文本（包含变量名与代码）
    key: Tuple[str,int]# (var_name, idx) 唯一键用于回填
    token_len: int = 0 # 该片段的 token 长度（用作预算控制）


class AMISelector:
    """
    用近似互信息(AMI)对变量代码片段进行筛选：
    AMI(c, q) = PPL(q) - PPL(q | c)，q 为多个草案函数名的集合，得分取平均。
    """
    def __init__(self, model_id: str = "gpt2", device: Optional[str] = None, max_length: int = 2048):
        if AutoTokenizer is None or AutoModelForCausalLM is None:
            raise RuntimeError("transformers 未安装，请先: pip install transformers torch --extra-index-url https://download.pytorch.org/whl/cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model.eval()
        if device is None:
            device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.max_length = max_length

    def _encode(self, text: str):
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.device)

    def conditional_ppl(self, prompt: str, target: str) -> float:
        """
        只对 target（答案部分）计算交叉熵；prompt 仅提供条件，不计入 loss。
        """
        pt = self._encode(prompt)
        tt = self._encode(target)

        # 拼接，并遮蔽掉 prompt 部分的 labels（设为 -100）
        input_ids = torch.cat([pt["input_ids"], tt["input_ids"]], dim=1)
        attention_mask = torch.cat([pt["attention_mask"], tt["attention_mask"]], dim=1)

        labels = input_ids.clone()
        labels[:, :pt["input_ids"].size(1)] = -100  # 仅对 target 计算 loss

        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss.item()
        ppl = math.exp(loss) if loss < 30 else float("inf")
        return ppl

    def tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def flatten_variable_snippets(self, variable_snippets: Dict[str, List[Any]]) -> List[SnippetUnit]:
        """
        将 {'var': [Snippet(...), ...]} 展开为单片段列表，文本格式尽量紧凑。
        期望 Snippet 有属性: func_name, code, depth。
        """
        units: List[SnippetUnit] = []
        for var_name, lst in sorted(variable_snippets.items()):
            for idx, sn in enumerate(lst):
                direction = "→" if getattr(sn, "depth", 0) >= 0 else "←"
                prefix = f"Variable {var_name} {direction} [{getattr(sn, 'func_name', 'unknown')}] "
                code = getattr(sn, "code", "").strip()
                text = prefix + code
                units.append(SnippetUnit(text=text, key=(var_name, idx)))
        # 预先计算 token_len
        for u in units:
            u.token_len = self.tokens(u.text)
        return units

    def greedy_select(self, base_prompt: str, draft_names: List[str],
                      candidates: List[SnippetUnit], token_budget: int,
                      step_limit: int = 50) -> List[SnippetUnit]:
        """
        贪心挑选片段：每次加入能最大降低平均 PPL 的片段，直到预算或边际收益<=0。
        """
        selected: List[SnippetUnit] = []
        used_tokens = 0

        def avg_ppl(prompt_extra: str) -> float:
            ps = base_prompt + prompt_extra
            ppls = [self.conditional_ppl(ps, dn) for dn in draft_names]
            # 过滤 inf/异常
            ppls = [p for p in ppls if p != float("inf")]
            return sum(ppls) / max(len(ppls), 1)

        baseline = avg_ppl("")  # PPL(q)
        step = 0

        while step < step_limit and candidates:
            step += 1
            best_gain = 0.0
            best_idx = -1
            best_prompt_extra = None

            current_extra = "".join([f"\n{u.text}" for u in selected])
            current_ppl = avg_ppl(current_extra) if selected else baseline

            for i, cand in enumerate(candidates):
                if used_tokens + cand.token_len > token_budget:
                    continue
                extra = current_extra + f"\n{cand.text}"
                ppl_with = avg_ppl(extra)          # PPL(q|c)
                gain = current_ppl - ppl_with      # AMI(c,q) 近似

                if gain > best_gain:
                    best_gain = gain
                    best_idx = i
                    best_prompt_extra = extra

            if best_idx < 0 or best_gain <= 0:
                break

            chosen = candidates.pop(best_idx)
            selected.append(chosen)
            used_tokens += chosen.token_len

        return selected

    def select_snippets(self, base_prompt: str, draft_names: List[str],
                        variable_snippets: Dict[str, List[Any]],
                        token_budget: int, cand_topk: int = 50) -> Dict[str, List[int]]:
        """
        返回 {var_name: [idx, ...]} 被选中的片段下标，用于上层回填。
        """
        units = self.flatten_variable_snippets(variable_snippets)
        # 限制候选数量，优先短片段（性价比）
        units = sorted(units, key=lambda u: (u.token_len, u.text))[:cand_topk]

        chosen = self.greedy_select(base_prompt, draft_names, units, token_budget)
        result: Dict[str, List[int]] = {}
        for u in chosen:
            result.setdefault(u.key[0], []).append(u.key[1])
        for k in result:
            result[k].sort()
        return result