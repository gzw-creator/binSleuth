import math
from typing import List

import numpy as np
import torch


class EntropyChunking:
    def __init__(self, model, tokenizer, device=None, threshold_k=2.5):
        self.model = model
        self.tokenizer = tokenizer
        self.device = model.device if device is None else device
        self.threshold_k = threshold_k
        self.cache = {}
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def split_into_sentences(self, text: str) -> List[str]:
        return text.split("\n")

    def calculate_sentence_ppl(self, sentences: List[str]) -> List[float]:
        """Independent line log2-PPL; no preceding-line conditioning (Eq. 9)."""
        values = []
        start_id = self.tokenizer.bos_token_id
        if start_id is None:
            start_id = self.tokenizer.eos_token_id
        if start_id is None:
            raise ValueError("Scoring requires a BOS or EOS token")
        for sentence in sentences:
            ids = self.tokenizer.encode(sentence, add_special_tokens=False)
            if not ids:
                values.append(math.inf)
                continue
            inputs = torch.tensor([[start_id] + ids], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=inputs).logits[0, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits, inputs[0, 1:])
            # log2(exp(NLL)) = NLL / log(2), without exp overflow.
            values.append(float(loss.item()) / math.log(2))
        return values

    def calculate_adaptive_thresholds(self, ppls: List[float], threshold_k=None):
        threshold_k = self.threshold_k if threshold_k is None else threshold_k
        valid = [value for value in ppls if math.isfinite(value)]
        if len(valid) < 3:
            threshold = 0.1
            return {"relative": threshold, "std": threshold}

        diffs = [
            abs(ppls[index] - ppls[index - 1])
            / max(abs(ppls[index - 1]), 1e-6)
            for index in range(1, len(ppls))
            if math.isfinite(ppls[index - 1]) and math.isfinite(ppls[index])
        ]
        if len(diffs) < 2:
            threshold = 0.1
            return {"relative": threshold, "std": threshold}

        values = np.asarray(diffs)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        threshold = median + threshold_k * mad
        return {"relative": threshold, "std": threshold}

    def find_ppl_spikes_adaptive(self, values: List[float], threshold: float):
        spikes = []
        for index in range(1, len(values) - 1):
            left, current, right = values[index - 1 : index + 2]
            if not all(math.isfinite(value) for value in (current, left, right)):
                continue
            left_delta = abs(current - left) / max(abs(left), 1e-6)
            right_delta = abs(current - right) / max(abs(right), 1e-6)
            # Use a local high-PPL peak and compare relative quantities on both
            # sides; this keeps the units consistent with the robust threshold.
            if current >= left and current >= right and (
                left_delta >= threshold or right_delta >= threshold
            ):
                spikes.append(index)
        return spikes

    def chunk_text_adaptive(self, text: str, threshold_k=None) -> List[str]:
        key = (text, threshold_k)
        if key in self.cache:
            return self.cache[key]
        sentences = self.split_into_sentences(text)
        ppls = self.calculate_sentence_ppl(sentences)
        threshold = self.calculate_adaptive_thresholds(ppls, threshold_k)["relative"]
        spike_indices = self.find_ppl_spikes_adaptive(ppls, threshold)
        split_points = [0] + [index + 1 for index in spike_indices] + [len(sentences)]
        chunks = [
            "\n".join(sentences[start:end])
            for start, end in zip(split_points, split_points[1:])
        ]
        self.cache[key] = chunks
        return chunks
