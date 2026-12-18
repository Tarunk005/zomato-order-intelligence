"""Local LLM wrapper: Qwen2.5-0.5B-Instruct via transformers on CPU, greedy decoding.

Set ZOMATO_LLM=stub to force the deterministic stub (also used automatically if the model cannot load).
"""
import os
from functools import lru_cache

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


class LocalLLM:
    def __init__(self, name=MODEL_NAME):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(42)
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.model.eval()
        self.torch = torch

    def generate(self, prompt, max_new_tokens=64, system=None):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        inputs = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@lru_cache(maxsize=1)
def get_llm():
    """Returns a LocalLLM, or None when the stub must be used."""
    if os.environ.get("ZOMATO_LLM", "").lower() == "stub":
        return None
    try:
        return LocalLLM()
    except Exception as exc:  # no download / not enough memory -> deterministic stub
        print(f"[llm] falling back to deterministic stub: {exc!r}")
        return None


def backend_name():
    return MODEL_NAME if get_llm() is not None else "deterministic-stub"
