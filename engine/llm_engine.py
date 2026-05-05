"""
engine/llm_engine.py
LLM Inference Engine for Jetson AGX Orin 64GB
GPU-accelerated via llama.cpp
"""

import subprocess
import time
import logging
from typing import Dict, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class LLMEngine:
    """
    GPU-accelerated LLM inference.
    Supports Mistral 7B, Qwen2.5 7B, Phi-3.5 Mini, Llama 3.1 8B.
    Expected: 30-40 tok/s on Jetson AGX Orin 64GB.
    """

    PROMPT_FORMATS = {
        "mistral": (
            "<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n"
            "{user} [/INST]"
        ),
        "chatml": (
            "<|im_start|>system\n{system}<|im_end|>\n"
            "<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "phi3": (
            "<|system|>\n{system}<|end|>\n"
            "<|user|>\n{user}<|end|>\n"
            "<|assistant|>\n"
        ),
        "llama3": (
            "<|begin_of_text|>"
            "<|start_header_id|>system<|end_header_id|>\n"
            "{system}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n"
            "{user}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n"
        )
    }

    def __init__(self,
                 model_path: Optional[str] = None,
                 llama_path: Optional[str] = None,
                 prompt_format: str = "mistral"):
        from config import cfg
        self.model_path    = model_path or cfg.MODEL_PATH
        self.llama_path    = llama_path or cfg.LLAMA_PATH
        self.prompt_format = prompt_format
        self.system_prompt = cfg.SYSTEM_PROMPT
        self.cfg           = cfg

        # Stats
        self.call_count   = 0
        self.total_tokens = 0
        self.total_time   = 0.0

        self._verify()

    def _verify(self):
        """Verify model and binary exist"""
        import os
        if os.path.exists(self.model_path):
            size = os.path.getsize(self.model_path) / (1024**3)
            logger.info(
                f"Model loaded: {self.model_path} "
                f"({size:.1f}GB)"
            )
        else:
            logger.warning(
                f"Model not found: {self.model_path}"
            )

    def build_prompt(self,
                      user_message: str,
                      context: str = "",
                      system_override: str = "") -> str:
        """Build formatted prompt for the model"""
        system = system_override or self.system_prompt

        if context:
            user = (
                f"{user_message}\n\n"
                f"Vehicle/Log Data:\n{context}"
            )
        else:
            user = user_message

        template = self.PROMPT_FORMATS.get(
            self.prompt_format,
            self.PROMPT_FORMATS["mistral"]
        )
        return template.format(system=system, user=user)

    def infer(self,
               question: str,
               context: str = "",
               max_tokens: int = None,
               timeout: int = 120) -> Dict:
        """
        Run GPU-accelerated inference.
        Returns dict with text, time, tokens, tok_per_sec.
        """
        self.call_count += 1
        max_tokens = max_tokens or self.cfg.MAX_TOKENS

        prompt = self.build_prompt(question, context)

        cmd = [
            self.llama_path,
            "-m",   self.model_path,
            "-p",   prompt,
            "-n",   str(max_tokens),
            "--ctx-size", str(self.cfg.CTX_SIZE),
            "-ngl", str(self.cfg.GPU_LAYERS),
            "-t",   str(self.cfg.CPU_THREADS),
            "--temp", str(self.cfg.TEMPERATURE),
            "--repeat-penalty",
                    str(self.cfg.REPEAT_PENALTY),
            "--no-display-prompt",
            "-b",   str(self.cfg.BATCH_SIZE),
            "-fa",
        ]

        start = time.time()

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            elapsed  = time.time() - start
            response = self._clean(result.stdout.strip())
            tokens   = len(response.split())
            speed    = tokens / elapsed if elapsed > 0 else 0

            self.total_tokens += tokens
            self.total_time   += elapsed

            return {
                "text":        response,
                "time":        round(elapsed, 2),
                "tokens":      tokens,
                "tok_per_sec": round(speed, 1),
                "success":     True,
                "call":        self.call_count
            }

        except subprocess.TimeoutExpired:
            return {
                "text":    "Response timeout. Please retry.",
                "success": False,
                "time":    timeout,
                "tokens":  0,
                "tok_per_sec": 0
            }
        except Exception as e:
            logger.error(f"Inference error: {e}")
            return {
                "text":    f"Error: {str(e)}",
                "success": False,
                "time":    0,
                "tokens":  0,
                "tok_per_sec": 0
            }

    def _clean(self, text: str) -> str:
        """Remove trailing incomplete sentences"""
        if not text:
            return text
        for ch in [".", "!", "?"]:
            idx = text.rfind(ch)
            if idx > len(text) // 2:
                return text[:idx + 1].strip()
        return text.strip()

    def get_stats(self) -> Dict:
        """Return performance statistics"""
        avg_time  = (self.total_time / self.call_count
                     if self.call_count else 0)
        avg_speed = (self.total_tokens / self.total_time
                     if self.total_time else 0)
        return {
            "total_calls":     self.call_count,
            "total_tokens":    self.total_tokens,
            "total_time_s":    round(self.total_time, 2),
            "avg_time_s":      round(avg_time, 2),
            "avg_tok_per_sec": round(avg_speed, 1),
            "model":           self.model_path
        }
