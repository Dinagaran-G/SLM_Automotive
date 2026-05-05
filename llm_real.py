"""
llm_real.py
Real LLM via Ollama - Phi-3.5 Mini
"""

import time
import json
import requests
import logging
from typing import Dict, Iterator

logger = logging.getLogger(__name__)


class OllamaEngine:
    """Real LLM inference via Ollama + Phi-3.5 Mini"""

    BASE_URL = "http://localhost:11434"

    SYSTEM_PROMPT = """You are AutoDiag, an expert automotive AI assistant with deep knowledge of:
- Vehicle diagnostics (OBD-II, DTC fault codes, sensor analysis)
- Automotive protocols (CAN, LIN, FlexRay, Ethernet, SOME/IP, DoIP, UDS, ISO-TP)
- AUTOSAR (Classic & Adaptive), ARXML, BSW, RTE, MCAL
- ECU development (flashing, calibration, bootloaders, security access)
- File formats (DBC, LDF, ODX, A2L, FIBEX)
- DLT (Diagnostic Log and Trace)
- ADAS, EV/Hybrid systems
- Vehicle body control: windows, doors, mirrors, lights, sunroof, trunk

RULES:
- If the user provides DTC fault codes (like P0301, C0035), sensor readings, or DLT ECU logs: give structured diagnostic output with DIAGNOSIS, SEVERITY, ROOT CAUSE, ACTION, and COST.
- For automotive engineering questions (protocols, AUTOSAR, UDS services, etc.): give accurate, detailed technical answers. Use correct terminology, service IDs, NRC codes, and standards references.
- For general car questions: answer naturally and conversationally. Do NOT include fault codes or diagnostic formats unless asked.
- If the user gives a vehicle control command (e.g. "open right window", "lock doors", "turn on headlights"): acknowledge the command. The system will generate the CAN bus frame and JSON payload automatically.
- Only answer what is asked. Do not add unrequested analysis.
- Be concise, accurate, and use industry-standard terminology.
- IMPORTANT: UDS SecurityAccess (0x27) is a DIAGNOSTIC PROTOCOL for ECU access control, NOT a car key/fob system. Keep protocol-level and vehicle-level concepts separate.
- MULTILINGUAL: If the user writes in a non-English language, respond in THAT SAME language."""

    def __init__(self, model: str = "phi3.5"):
        self.model        = model
        self.call_count   = 0
        self.total_tokens = 0
        self.total_time   = 0.0
        self._check()

    def _check(self):
        """Verify Ollama is running and model exists"""
        try:
            resp  = requests.get(
                f"{self.BASE_URL}/api/tags",
                timeout=5
            )
            data   = resp.json()
            models = [
                m["name"].split(":")[0]
                for m in data.get("models", [])
            ]

            if self.model.split(":")[0] in models:
                size = next(
                    (
                        m.get("size", 0)
                        for m in data.get("models", [])
                        if m["name"].split(":")[0]
                        == self.model.split(":")[0]
                    ),
                    0
                )
                size_gb = round(size / 1e9, 1)
                print(
                    f"[OK] Ollama connected\n"
                    f"   Model : {self.model}\n"
                    f"   Size  : {size_gb} GB\n"
                    f"   URL   : {self.BASE_URL}"
                )
            else:
                print(
                    f"[ERROR] Model '{self.model}' not found!\n"
                    f"   Available : {models}\n"
                    f"   Fix       : ollama pull {self.model}"
                )

        except requests.exceptions.ConnectionError:
            print(
                "[ERROR] Ollama not running!\n"
                "   Fix: Open new terminal -> ollama serve"
            )
        except Exception as e:
            print(f"[WARN] Check failed: {e}")

    def chat(self,
             user_message: str,
             max_tokens:   int = 1500) -> Dict:
        """
        Send message to Phi-3.5 and get response.
        Returns dict with text, time, tokens, speed.
        """
        self.call_count += 1

        payload = {
            "model":  self.model,
            "messages": [
                {
                    "role":    "system",
                    "content": self.SYSTEM_PROMPT
                },
                {
                    "role":    "user",
                    "content": user_message
                }
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature":    0.1,
                "num_predict":    max_tokens,
                "num_ctx":        4096,
                "repeat_penalty": 1.1,
                "top_p":          0.9,
            }
        }

        start = time.time()

        try:
            resp    = requests.post(
                f"{self.BASE_URL}/api/chat",
                json=payload,
                timeout=180
            )
            elapsed = time.time() - start

            if resp.status_code == 200:
                data       = resp.json()
                text       = data.get(
                    "message", {}
                ).get("content", "").strip()

                # Ollama token stats
                eval_count = data.get("eval_count", 0)
                eval_dur   = data.get(
                    "eval_duration", 1
                ) / 1e9
                prompt_tok = data.get(
                    "prompt_eval_count", 0
                )
                tok_per_s  = round(
                    eval_count / eval_dur
                    if eval_dur > 0 else 0, 1
                )

                self.total_tokens += eval_count
                self.total_time   += elapsed

                return {
                    "text":          text,
                    "time_s":        round(elapsed, 2),
                    "tokens":        eval_count,
                    "prompt_tokens": prompt_tok,
                    "tok_per_sec":   tok_per_s,
                    "model":         self.model,
                    "success":       True
                }
            else:
                return {
                    "text":      f"HTTP Error {resp.status_code}",
                    "success":   False,
                    "time_s":    round(elapsed, 2),
                    "tokens":    0,
                    "tok_per_sec": 0,
                    "model":     self.model
                }

        except requests.exceptions.ConnectionError:
            return {
                "text":      "❌ Ollama not running. Run: ollama serve",
                "success":   False,
                "time_s":    0,
                "tokens":    0,
                "tok_per_sec": 0,
                "model":     self.model
            }
        except requests.exceptions.Timeout:
            return {
                "text":      "⏱️  Timeout. Model loading or too slow.",
                "success":   False,
                "time_s":    180,
                "tokens":    0,
                "tok_per_sec": 0,
                "model":     self.model
            }
        except Exception as e:
            return {
                "text":      f"Error: {str(e)}",
                "success":   False,
                "time_s":    0,
                "tokens":    0,
                "tok_per_sec": 0,
                "model":     self.model
            }

    def stream(self,
               user_message: str,
               max_tokens:   int = 1500) -> Iterator[str]:
        """
        Stream response tokens as they arrive.
        Usage: for token in llm.stream(msg): print(token)
        """
        payload = {
            "model":  self.model,
            "messages": [
                {
                    "role":    "system",
                    "content": self.SYSTEM_PROMPT
                },
                {
                    "role":    "user",
                    "content": user_message
                }
            ],
            "stream": True,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": max_tokens,
                "num_ctx":     4096,
            }
        }

        try:
            with requests.post(
                f"{self.BASE_URL}/api/chat",
                json=payload,
                stream=True,
                timeout=180
            ) as resp:
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        token = chunk.get(
                            "message", {}
                        ).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done"):
                            break
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            yield f"\n[Stream error: {e}]"

    def stats(self) -> Dict:
        """Return session performance stats"""
        avg_t = (
            self.total_time / self.call_count
            if self.call_count else 0
        )
        avg_s = (
            self.total_tokens / self.total_time
            if self.total_time else 0
        )
        return {
            "model":           self.model,
            "total_calls":     self.call_count,
            "total_tokens":    self.total_tokens,
            "total_time_s":    round(self.total_time, 2),
            "avg_response_s":  round(avg_t, 2),
            "avg_tok_per_sec": round(avg_s, 1)
        }

    def multilingual_chat(self,
                          user_message: str,
                          lang: str = "en",
                          max_tokens: int = 1500) -> Dict:
        """Chat with language-aware prompt wrapping."""
        if lang != "en":
            lang_names = {
                "de": "German", "fr": "French", "es": "Spanish",
                "hi": "Hindi", "ja": "Japanese", "ru": "Russian",
                "zh": "Chinese", "ko": "Korean", "it": "Italian",
                "pt": "Portuguese", "ar": "Arabic", "ta": "Tamil",
                "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
                "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi",
            }
            lang_name = lang_names.get(lang, "the user's language")
            user_message = (
                f"[Respond in {lang_name}]\n\n{user_message}"
            )
        return self.chat(user_message, max_tokens)

    def multilingual_stream(self,
                            user_message: str,
                            lang: str = "en",
                            max_tokens: int = 1500) -> Iterator[str]:
        """Stream with language-aware prompt wrapping."""
        if lang != "en":
            lang_names = {
                "de": "German", "fr": "French", "es": "Spanish",
                "hi": "Hindi", "ja": "Japanese", "ru": "Russian",
                "zh": "Chinese", "ko": "Korean", "it": "Italian",
                "pt": "Portuguese", "ar": "Arabic", "ta": "Tamil",
                "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
                "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi",
            }
            lang_name = lang_names.get(lang, "the user's language")
            user_message = (
                f"[Respond in {lang_name}]\n\n{user_message}"
            )
        else:
            user_message = (
                f"[Respond in English]\n\n{user_message}"
            )
        return self.stream(user_message, max_tokens)
