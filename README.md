# Automotive SLM — Edge Diagnostic AI

Real-time automotive diagnostics powered by on-device LLMs.
Supports OBD-II, CAN Bus, DLT log analysis, multi-layer intrusion detection, and natural-language vehicle command control.

**Primary target:** NVIDIA Jetson AGX Orin 64 GB · Mistral 7B (llama.cpp)  
**Local desktop / CI:** Phi-3.5 Mini via Ollama (no GPU required for simulation mode)

---

## Features

| Area | Capability |
|---|---|
| **Diagnostics** | OBD-II live data, DTC fault-code analysis, pattern detection |
| **Bus monitoring** | CAN Bus listener, DLT (Diagnostic Log & Trace) parser |
| **DLT middleware** | Time-windowed preprocessing, anomaly categorisation, adaptive window sizing |
| **Security (IDS)** | 5-layer intrusion detection: injection, replay, DoS/flood, impersonation, fuzzing |
| **LLM inference** | Mistral 7B via llama.cpp *or* Phi-3.5 Mini via Ollama |
| **Vehicle commands** | Natural-language → CAN frame + JSON payload (windows, doors, lights, HVAC, …) |
| **Multilingual** | Prompts and responses in EN / DE / FR / ES / IT and more |
| **Web GUI** | Streamlit app — upload DLT logs, analyse DTCs, chat with the AI |
| **Simulation** | Full hardware-free mode with mock LLM and synthetic scenario runner |
| **Fine-tuning** | LoRA/QLoRA fine-tune pipeline with 50+ automotive use-case dataset |
| **Benchmarking** | Side-by-side comparison of Mistral 7B, Phi-3.5 Mini, Qwen2.5 7B, Llama 3.1 8B |

---
## Quick Start

### Option A — Simulation (no hardware, no GPU)

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run interactive simulation with mock LLM
python simulate.py

# 4. Run all test scenarios automatically
python simulate.py --test

# 5. Run a specific scenario
python simulate.py --scenario overheating

# 6. Analyse a single DTC
python simulate.py --dtc P0301
```

### Option B — Real AI via Ollama (no hardware required)

```bash
# 1. Install Ollama  →  https://ollama.com
ollama pull phi3.5

# 2. Run interactive CLI
python simulate_real.py

# 3. Stream responses
python simulate_real.py --stream

# 4. Launch Streamlit web GUI
streamlit run app.py
```

////////////////******* "This part is only if you have HW" *******////////////////
////////////////**************************************************///////////////

### Option C — Full hardware (Jetson AGX Orin)

```bash
# 1. One-shot setup
chmod +x setup.sh download_model.sh run.sh
./setup.sh

# 2. Download Mistral 7B GGUF
./download_model.sh

# 3. (Optional) Build dataset and fine-tune
python prepare_dataset.py
python finetune.py
bash convert_to_gguf.sh

# 4. Run
./run.sh
```

---

## Configuration

All settings are in `config.py` and can be overridden via environment variables or a `.env` file (see `.env.example`).

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `mistral-7b-instruct-v0.3.Q4_K_M.gguf` | GGUF model filename |
| `MODEL_DIR` | `./models` | Directory containing GGUF models |
| `SIMULATION_MODE` | `true` | Bypass real OBD-II / CAN hardware |
| `OBD_PORT` | `/dev/ttyUSB0` | OBD-II serial port |
| `CAN_INTERFACE` | `can0` | CAN network interface |
| `DLT_PORT` | `3490` | DLT daemon TCP port |
| `DLT_WINDOW_MS` | `500` | DLT time-window size (ms) |
| `BASELINE_LEARN_KM_MIN` | `500` | Min km before IDS baseline locks in |

---

## Intrusion Detection System (IDS)

`analysis/ids_detector.py` implements five detection layers on top of DLT windows:

| Layer | What it detects |
|---|---|
| **Injection** | Event keys not seen during baseline learning |
| **Replay** | Identical message-template sequences repeated across windows |
| **DoS / Flood** | Single source dominating a window by message count |
| **Impersonation** | Clock-skew deviation on per-key inter-message timing |
| **Fuzzing** | Elevated parse-error / malformed-field ratio |

Each detector returns a score (0–1). The weighted confidence score triggers:
- **≥ 0.60** → `ALERT` (immediate action)
- **0.30–0.59** → `LOG_ONLY`
- **< 0.30** → benign

---

## Benchmarking

Compare four models on automotive tasks:

```bash
python benchmark.py
```

Models evaluated: Mistral 7B v0.3 · Qwen2.5 7B · Phi-3.5 Mini 3.8B · Llama 3.1 8B

---

## Fine-tuning

```bash
# Build dataset
python prepare_dataset.py

# Fine-tune (LoRA / QLoRA)
python finetune.py

# Convert to GGUF for llama.cpp
bash convert_to_gguf.sh
```

Training data lives in `dataset/` and covers 50+ labelled automotive use cases across sensor queries, DTC codes, DLT analysis, safety, maintenance, and multilingual inputs.

---

## Dependencies

Key packages (see `requirements.txt` for full list):

- **ML:** `torch`, `transformers`, `peft`, `trl`, `bitsandbytes`
- **Automotive:** `obd`, `python-can`, `pyserial`
- **Inference:** llama.cpp (binary) or Ollama
- **UI:** `streamlit`, `flask`, `flask-socketio`
- **Utilities:** `python-dotenv`, `psutil`, `SpeechRecognition`
