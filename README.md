# Automotive SLM — Edge Diagnostic AI

## Jetson AGX Orin 64GB + Mistral 7B

Real-time automotive diagnostics using OBD-II, CAN Bus,
DLT logs, and LLM-powered analysis.

---

## Quick Start

```bash
# 1. Setup
chmod +x setup.sh download_model.sh run.sh
./setup.sh

# 2. Download model
./download_model.sh

# 3. (Optional) Build dataset and fine-tune
python prepare_dataset.py
python finetune.py
bash convert_to_gguf.sh

# 4. Run
./run.sh
