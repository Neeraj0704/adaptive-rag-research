"""Thin Ollama client that records the cost of every call.

We call /api/generate in raw mode with an explicit chat template so we can
*prefill* the assistant turn with the chain-of-thought written so far (IRCoT
generates the CoT one sentence at a time).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import requests


@dataclass
class Gen:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency: float
    tokens: list = field(default_factory=list)   # [(token, logprob, {alt: logprob})]


@dataclass
class CostMeter:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_time: float = 0.0

    def add(self, g: Gen):
        self.llm_calls += 1
        self.prompt_tokens += g.prompt_tokens
        self.completion_tokens += g.completion_tokens
        self.llm_time += g.latency


TEMPLATES = {
    # Llama 3.x instruct
    "llama3": ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
               "<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
               "<|start_header_id|>assistant<|end_header_id|>\n\n{prefill}"),
    # Qwen 2.5 / ChatML
    "chatml": ("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
               "<|im_start|>assistant\n{prefill}"),
}


def template_for(model: str) -> str:
    m = model.lower()
    if "llama3" in m or "llama-3" in m:
        return "llama3"
    if "qwen" in m:
        return "chatml"
    raise ValueError(f"no chat template registered for {model}; add one to TEMPLATES")


class LLM:
    def __init__(self, model, host="http://localhost:11434", num_ctx=8192, temperature=0.0, meter=None):
        self.model, self.host, self.num_ctx, self.temperature = model, host, num_ctx, temperature
        self.meter = meter or CostMeter()
        self.session = requests.Session()

    def chat_prompt(self, system: str, user: str, prefill: str = "") -> str:
        return TEMPLATES[template_for(self.model)].format(system=system, user=user, prefill=prefill)

    def generate(self, prompt: str, max_tokens=64, stop=None, logprobs=False, top_logprobs=0) -> Gen:
        body = {
            "model": self.model, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": self.temperature, "num_predict": max_tokens,
                        "num_ctx": self.num_ctx, "seed": 0, **({"stop": stop} if stop else {})},
        }
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        t = time.time()
        for attempt in range(3):
            try:
                r = self.session.post(f"{self.host}/api/generate", json=body, timeout=600)
                r.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(3)
        j = r.json()
        toks = []
        for t_ in j.get("logprobs") or []:
            alts = {a["token"]: a["logprob"] for a in t_.get("top_logprobs") or []}
            toks.append((t_["token"], t_["logprob"], alts))
        g = Gen(j.get("response", ""), j.get("prompt_eval_count", 0) or 0, j.get("eval_count", 0) or 0,
                time.time() - t, toks)
        self.meter.add(g)
        return g


def prob(logprob: float) -> float:
    return math.exp(logprob)
