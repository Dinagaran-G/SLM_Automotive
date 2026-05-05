#!/bin/bash
# setup.sh — Complete project setup for Jetson AGX Orin 64GB

set -e

echo "══════════════════════════════════════════════"
echo "  AUTOMOTIVE SLM PROJECT SETUP"
echo "  Jetson AGX Orin 64GB + Mistral 7B"
echo "══════════════════════════════════════════════"

# ── System packages ───────────────────────────────
echo ""
echo "[1/6] Installing system packages..."
sudo apt update -qq
sudo apt install -y \
    git cmake build-essential \
    python3-pip python3-dev python3-venv \
    libusb-1.0-0-dev \
    can-utils \
    libasound2-dev portaudio19-dev \
    screen htop nvtop

# ── Python environment ────────────────────────────
echo ""
echo "[2/6] Setting up Python environment..."
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip -q

pip install -r requirements.txt -q
echo "   ✅ Python packages installed"

# ── llama.cpp build ───────────────────────────────
echo ""
echo "[3/6] Building llama.cpp with CUDA support..."
if [ ! -d "llama.cpp" ]; then
    git clone https://github.com/ggerganov/llama.cpp
fi
cd llama.cpp

cmake -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_CURL=ON

cmake --build build --config Release -j$(nproc)
cd ..

sudo mkdir -p /opt/llama.cpp
sudo cp -r llama.cpp/build/bin/* /opt/llama.cpp/build/bin/ \
    2>/dev/null || true

echo "   ✅ llama.cpp built with CUDA"

# ── Model directory ───────────────────────────────
echo ""
echo "[4/6] Setting up model directory..."
sudo mkdir -p /nvme/models
sudo chown $USER /nvme/models
mkdir -p ./models ./dataset ./logs ./output

echo "   ✅ Directories created"

# ── Environment file ──────────────────────────────
echo ""
echo "[5/6] Creating environment file..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "   ⚠️  Edit .env with your settings"
fi

# ── CAN interface ─────────────────────────────────
echo ""
echo "[6/6] Setting up CAN interface..."
sudo modprobe can
sudo modprobe can_raw
sudo modprobe vcan

# Create virtual CAN for testing
if ! ip link show vcan0 &>/dev/null; then
    sudo ip link add dev vcan0 type vcan
    sudo ip link set up vcan0
    echo "   ✅ Virtual CAN interface (vcan0) created"
fi

# ── Jetson performance ────────────────────────────
echo ""
echo "Configuring Jetson for maximum performance..."
sudo nvpmodel -m 0 2>/dev/null || true
sudo jetson_clocks 2>/dev/null || true

# ── Summary ───────────────────────────────────────
echo ""
echo "══════════════════════════════════════════════"
echo "  ✅ SETUP COMPLETE!"
echo "══════════════════════════════════════════════"
echo ""
echo "NEXT STEPS:"
echo ""
echo "  1. Download model:"
echo "     bash download_model.sh"
echo ""
echo "  2. Build dataset:"
echo "     python prepare_dataset.py"
echo ""
echo "  3. Fine-tune (on GPU machine):"
echo "     python finetune.py"
echo ""
echo "  4. Run system:"
echo "     bash run.sh"
echo ""
