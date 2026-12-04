"""Generadores decoder-only de Hugging Face, cuantizados a 4 bits (Dettmers et al., 2023).

Decodificación greedy (do_sample=False) para que las corridas sean reproducibles.
"""
from __future__ import annotations

import gc
import os
import time


def load_causal_lm(model_id: str, **kwargs):
    """Carga compatible con transformers 4.x y 5.x.

    En 5.x se desactivan los "kernels" del Hub (necesitan triton, que no existe en Windows)
    y el argumento de precisión se llama 'dtype' en lugar de 'torch_dtype'."""
    import transformers
    from transformers import AutoModelForCausalLM

    major = int(transformers.__version__.split(".")[0])
    if major >= 5:
        kwargs.setdefault("use_kernels", False)
        if "torch_dtype" in kwargs:
            kwargs["dtype"] = kwargs.pop("torch_dtype")
    return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


class HFGenerator:
    def __init__(self, model_id: str, load_in_4bit: bool = True, max_new_tokens: int = 256,
                 adapter_path: str | None = None):
        self.model_id = model_id
        self.adapter_path = adapter_path  # adaptador LoRA opcional (models/lora_qwen_seed<s>)
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.tok = None
        self.load_seconds = None

    def load(self) -> "HFGenerator":
        import torch
        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        token = os.environ.get("HF_TOKEN")  # necesario para Llama 3.2 (modelo con licencia)
        cuda = torch.cuda.is_available()
        kwargs = {}
        if self.load_in_4bit and cuda:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        else:
            kwargs["torch_dtype"] = torch.float16 if cuda else torch.float32
        self.tok = AutoTokenizer.from_pretrained(self.model_id, token=token)
        self.model = load_causal_lm(self.model_id, token=token, device_map="auto" if cuda else None, **kwargs)
        if self.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
        self.model.eval()
        self.load_seconds = time.perf_counter() - t0
        return self

    def generate(self, messages: list[dict]) -> dict:
        import torch

        if self.model is None:
            self.load()
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=pad)
        new = out[0, enc["input_ids"].shape[1]:]
        return {"text": self.tok.decode(new, skip_special_tokens=True).strip(),
                "prompt_tokens": int(enc["input_ids"].shape[1]), "new_tokens": int(new.shape[0])}

    def unload(self) -> None:
        """Libera la VRAM antes de cargar el siguiente generador."""
        self.model = None
        self.tok = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class EchoGenerator:
    """Generador falso para pruebas: cita el primer fragmento o rechaza si no hay contexto."""

    def generate(self, messages: list[dict]) -> dict:
        user = messages[-1]["content"]
        if "FRAGMENTOS:" not in user:
            return {"text": "Respuesta sin fuentes.", "prompt_tokens": 0, "new_tokens": 3}
        header = user.split("\n")[1]  # "[1] Norma, Artículo N (...)"
        ref = header.split("] ", 1)[1].split(" (")[0]
        return {"text": f"Según el fragmento, aplica lo indicado [{ref}].", "prompt_tokens": 0, "new_tokens": 8}
