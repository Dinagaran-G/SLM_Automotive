#!/bin/bash
# run.sh — Launch the automotive AI system

echo "🚗 Starting Automotive Diagnostic AI..."

# Activate environment
source venv/bin/activate

# Set Jetson to max performance
sudo nvpmodel -m 0 2>/dev/null || true
sudo jetson_clocks 2>/dev/null || true

# Load .env
if [ -f .env ]; then
    export $(cat .env | grep -v '#' | xargs)
fi

# Check model
MODEL_PATH="${MODEL_DIR:-./models}/${MODEL_NAME:-mistral-7b-instruct-v0.3.Q4_K_M.gguf}"

if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ Model not found: $MODEL_PATH"
    echo "   Run: bash download_model.sh"
    exit 1
fi

echo "✅ Model: $MODEL_PATH"
echo "✅ Starting system..."
echo ""

# Run main system
python main.py
