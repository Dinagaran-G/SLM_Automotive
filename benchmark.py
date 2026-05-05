"""
benchmark.py
Compare multiple LLM models on automotive tasks
"""

import subprocess
import time
import json
from datetime import datetime
from typing import Dict, List

MODELS = {
    "mistral_7b": {
        "path":   "/nvme/models/mistral-7b-instruct-v0.3.Q4_K_M.gguf",
        "name":   "Mistral 7B v0.3",
        "format": "mistral"
    },
    "qwen25_7b": {
        "path":   "/nvme/models/qwen2.5-7b-instruct-q4_k_m.gguf",
        "name":   "Qwen2.5 7B",
        "format": "chatml"
    },
    "phi35_mini": {
        "path":   "/nvme/models/Phi-3.5-mini-instruct-Q4_K_M.gguf",
        "name":   "Phi-3.5 Mini 3.8B",
        "format": "phi3"
    },
    "llama31_8b": {
        "path":   "/nvme/models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "name":   "Llama 3.1 8B",
        "format": "llama3"
    }
}

LLAMA_PATH = "/opt/llama.cpp/build/bin/llama-cli"

SYSTEM = (
    "You are AutoDiag, expert automotive AI assistant. "
    "Provide precise diagnostic analysis."
)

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

TESTS = [
    {
        "id":       "T01",
        "category": "DTC",
        "q":        "What does OBD code P0301 mean? "
                    "Include causes, severity, repair cost.",
        "keywords": ["cylinder", "misfire", "spark",
                     "severity", "cost"]
    },
    {
        "id":       "T02",
        "category": "SENSOR",
        "q":        "Analyze: RPM:3400, Coolant:115°C, "
                    "Oil_Pressure:14PSI. What is the situation?",
        "keywords": ["critical", "overheat", "pull",
                     "immediately", "oil"]
    },
    {
        "id":       "T03",
        "category": "DLT",
        "q":        "DLT logs: ERROR Fuel pressure 280kPa. "
                    "FATAL Fuel rail 220kPa. Root cause?",
        "keywords": ["fuel pump", "pressure",
                     "injector", "critical"]
    },
    {
        "id":       "T04",
        "category": "MAINTENANCE",
        "q":        "My car has 45,000km. What maintenance is due?",
        "keywords": ["oil", "filter", "tire",
                     "brake", "service"]
    },
    {
        "id":       "T05",
        "category": "INTERACTION",
        "q":        "Grinding noise when braking. Should I be worried?",
        "keywords": ["brake", "pads", "safety",
                     "mechanic", "urgent"]
    }
]


def format_prompt(question: str, fmt: str) -> str:
    template = PROMPT_FORMATS.get(
        fmt, PROMPT_FORMATS["mistral"]
    )
    return template.format(system=SYSTEM, user=question)


def run_inference(model_path: str,
                   prompt: str,
                   max_tokens: int = 250) -> Dict:
    cmd = [
        LLAMA_PATH,
        "-m",   model_path,
        "-p",   prompt,
        "-n",   str(max_tokens),
        "--ctx-size", "4096",
        "-ngl", "99",
        "-t",   "2",
        "--temp", "0.1",
        "--repeat-penalty", "1.1",
        "--no-display-prompt",
        "-b",   "2048",
        "-fa",
    ]

    start = time.time()
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=90
        )
        elapsed  = time.time() - start
        response = r.stdout.strip()
        tokens   = len(response.split())
        return {
            "response":    response,
            "time_s":      round(elapsed, 2),
            "tokens":      tokens,
            "tok_per_sec": round(tokens/elapsed, 1)
                           if elapsed else 0,
            "success":     True
        }
    except Exception as e:
        return {
            "response":    str(e),
            "time_s":      0,
            "tokens":      0,
            "tok_per_sec": 0,
            "success":     False
        }


def evaluate(response: str, test: Dict) -> float:
    resp_lower = response.lower()
    kw_found   = sum(
        1 for kw in test["keywords"]
        if kw.lower() in resp_lower
    )
    kw_score   = kw_found / len(test["keywords"])

    words = len(response.split())
    if words < 30:
        len_score = 0.3
    elif words <= 300:
        len_score = 1.0
    else:
        len_score = 0.8

    action_words = [
        "should", "must", "immediately",
        "mechanic", "repair", "replace", "check"
    ]
    has_action = any(
        w in resp_lower for w in action_words
    )

    return round(
        kw_score * 0.6 +
        len_score * 0.2 +
        (0.2 if has_action else 0),
        2
    )


def main():
    import sys
    import os

    print("=" * 55)
    print("  AUTOMOTIVE MODEL BENCHMARK")
    print(f"  Jetson AGX Orin 64GB")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 55)

    model_keys = sys.argv[1:] or list(MODELS.keys())
    results    = {}

    for key in model_keys:
        if key not in MODELS:
            continue

        model_cfg = MODELS[key]

        if not os.path.exists(model_cfg["path"]):
            print(f"\n⚠️  Skipping {model_cfg['name']}: "
                  f"model not found")
            continue

        print(f"\n{'─'*50}")
        print(f"🤖 {model_cfg['name']}")
        print(f"{'─'*50}")

        scores = []
        times  = []
        speeds = []

        for test in TESTS:
            prompt = format_prompt(
                test["q"], model_cfg["format"]
            )
            result = run_inference(
                model_cfg["path"], prompt
            )

            if result["success"]:
                score = evaluate(result["response"], test)
                scores.append(score)
                times.append(result["time_s"])
                speeds.append(result["tok_per_sec"])

                print(f"\n  [{test['id']}] {test['category']}")
                print(f"  Q: {test['q'][:55]}...")
                print(f"  A: {result['response'][:100]}...")
                print(f"  Score: {score*10:.1f}/10 | "
                      f"{result['time_s']}s | "
                      f"{result['tok_per_sec']} tok/s")

        if scores:
            results[key] = {
                "name":      model_cfg["name"],
                "avg_score": round(
                    sum(scores)/len(scores)*10, 2
                ),
                "avg_time":  round(
                    sum(times)/len(times), 2
                ),
                "avg_speed": round(
                    sum(speeds)/len(speeds), 1
                )
            }

    # Final comparison
    print(f"\n{'='*55}")
    print("  📊 FINAL RESULTS")
    print("=" * 55)
    print(f"{'Model':<25} {'Score':>8} "
          f"{'Speed':>10} {'Time':>8}")
    print("─" * 55)

    sorted_results = sorted(
        results.values(),
        key=lambda x: x["avg_score"],
        reverse=True
    )

    medals = ["🥇", "🥈", "🥉", "4️⃣ "]
    for i, r in enumerate(sorted_results):
        m = medals[i] if i < len(medals) else "   "
        print(
            f"{m} {r['name']:<22}"
            f"{r['avg_score']:>6}/10"
            f"{r['avg_speed']:>8} tok/s"
            f"{r['avg_time']:>7}s"
        )

    if sorted_results:
        winner = sorted_results[0]
        print(f"\n🏆 WINNER: {winner['name']}")

    # Save results
    fname = (
        f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        f".json"
    )
    with open(fname, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Results saved: {fname}")


if __name__ == "__main__":
    main()
