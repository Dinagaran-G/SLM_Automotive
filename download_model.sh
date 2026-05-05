#!/bin/bash
# download_model.sh — Download recommended models

MODEL_DIR="${MODEL_DIR:-/nvme/models}"
mkdir -p "$MODEL_DIR"

pip install huggingface-hub -q

echo "═══════════════════════════════════════"
echo "  DOWNLOADING AUTOMOTIVE AI MODELS"
echo "═══════════════════════════════════════"

# Primary: Mistral 7B v0.3
echo ""
echo "📥 [1/3] Mistral 7B v0.3 (Q4_K_M) — 4.1GB"
huggingface-cli download \
    TheBloke/Mistral-7B-Instruct-v0.3-GGUF \
    mistral-7b-instruct-v0.3.Q4_K_M.gguf \
    --local-dir "$MODEL_DIR"
echo "   ✅ Done"

# Secondary: Phi-3.5 Mini (fast)
echo ""
echo "📥 [2/3] Phi-3.5 Mini 3.8B (Q4_K_M) — 2.2GB"
huggingface-cli download \
    bartowski/Phi-3.5-mini-instruct-GGUF \
    Phi-3.5-mini-instruct-Q4_K_M.gguf \
    --local-dir "$MODEL_DIR"
echo "   ✅ Done"

# Optional: Qwen2.5 7B (best quality)
echo ""
echo "📥 [3/3] Qwen2.5 7B (Q4_K_M) — 4.4GB"
huggingface-cli download \
    Qwen/Qwen2.5-7B-Instruct-GGUF \
    qwen2.5-7b-instruct-q4_k_m.gguf \
    --local-dir "$MODEL_DIR"
echo "   ✅ Done"

echo ""
echo "═══════════════════════════════════════"
echo "  ALL MODELS DOWNLOADED!"
ls -lh "$MODEL_DIR"/*.gguf
echo "═══════════════════════════════════════"
