"""
config.py
Central configuration for Automotive SLM System
Jetson AGX Orin 64GB + Mistral 7B
"""

import os
from dotenv import load_dotenv

load_dotenv()


class SystemConfig:

    # ── Hardware ──────────────────────────────
    JETSON_MODEL    = "AGX_ORIN_64GB"
    GPU_CORES       = 2048
    TOTAL_RAM_GB    = 64

    # ── Model ─────────────────────────────────
    MODEL_NAME      = os.getenv(
        "MODEL_NAME",
        "mistral-7b-instruct-v0.3.Q4_K_M.gguf"
    )
    MODEL_DIR       = os.getenv("MODEL_DIR", "./models")
    LLAMA_PATH      = os.getenv(
        "LLAMA_PATH",
        "./llama.cpp/build/bin/llama-cli"
    )

    @property
    def MODEL_PATH(self):
        return os.path.join(self.MODEL_DIR, self.MODEL_NAME)

    # ── Inference ─────────────────────────────
    GPU_LAYERS      = 99
    CPU_THREADS     = 2
    CTX_SIZE        = 4096
    MAX_TOKENS      = 512
    TEMPERATURE     = 0.1
    BATCH_SIZE      = 2048
    REPEAT_PENALTY  = 1.1

    # ── OBD-II ────────────────────────────────
    OBD_PORT        = os.getenv("OBD_PORT", "/dev/ttyUSB0")
    OBD_BAUDRATE    = int(os.getenv("OBD_BAUDRATE", 38400))
    OBD_POLL_SEC    = 2
    SIMULATION_MODE = os.getenv("SIMULATION_MODE", "true").lower() == "true"

    # ── CAN Bus ───────────────────────────────
    CAN_INTERFACE   = os.getenv("CAN_INTERFACE", "can0")
    CAN_BITRATE     = int(os.getenv("CAN_BITRATE", 500000))

    # ── DLT ───────────────────────────────────
    DLT_LOG_DIR     = os.getenv("DLT_LOG_DIR", "/var/log/dlt")
    DLT_PORT        = int(os.getenv("DLT_PORT", 3490))
    DLT_CHUNK_LINES = 50

    # ── DLT Middleware / Preprocessing ────────
    DLT_PRIORITY_LEVELS = ["FATAL", "ERROR", "WARN"]
    DLT_INCLUDE_INFO_SAMPLE = True
    DLT_INFO_SAMPLE_RATE = float(
        os.getenv("DLT_INFO_SAMPLE_RATE", 0.05)
    )
    DLT_WINDOW_MS = int(os.getenv("DLT_WINDOW_MS", 500))
    DLT_WINDOW_MIN_MS = 100
    DLT_WINDOW_MAX_MS = 1000
    DLT_MAX_MSG_PER_WINDOW = int(
        os.getenv("DLT_MAX_MSG_PER_WINDOW", 1000)
    )

    # ── Baseline Learning ─────────────────────
    BASELINE_LEARNING_MODE = True
    BASELINE_LEARN_KM_MIN = int(
        os.getenv("BASELINE_LEARN_KM_MIN", 500)
    )
    BASELINE_LEARN_KM_MAX = int(
        os.getenv("BASELINE_LEARN_KM_MAX", 1000)
    )
    BASELINE_SAVE_PATH = os.getenv(
        "BASELINE_SAVE_PATH", "./logs/dlt_baseline.json"
    )

    # ── Anomaly Thresholds ────────────────────
    ANOM_SEQ_MIN_PROB = float(os.getenv("ANOM_SEQ_MIN_PROB", 0.01))
    ANOM_FREQ_Z = float(os.getenv("ANOM_FREQ_Z", 3.0))
    ANOM_TIMING_PCTL = float(os.getenv("ANOM_TIMING_PCTL", 0.99))
    ANOM_ABSENCE_GRACE_WINDOWS = int(
        os.getenv("ANOM_ABSENCE_GRACE_WINDOWS", 3)
    )

    # ── Metrics ───────────────────────────────
    ENABLE_DLT_METRICS = True
    METRICS_OUT_PATH = os.getenv(
        "METRICS_OUT_PATH", "./logs/dlt_metrics.json"
    )
    # ── Intrusion Detection System (IDS) ───────────────────────
    IDS_ENABLED = os.getenv("IDS_ENABLED", "true").lower() == "true"

    # Confidence score thresholds (0-1)
    IDS_ALERT_THRESHOLD    = float(os.getenv("IDS_ALERT_THRESHOLD", 0.60))
    IDS_LOG_ONLY_THRESHOLD = float(os.getenv("IDS_LOG_ONLY_THRESHOLD", 0.30))

    # Injection: min ratio of unknown event_keys to trigger
    IDS_INJECTION_MIN_RATIO = float(
        os.getenv("IDS_INJECTION_MIN_RATIO", 0.05)
    )
    # DoS: fraction of messages from one source to flag as flood
    IDS_DOS_DOMINANCE_RATIO = float(
        os.getenv("IDS_DOS_DOMINANCE_RATIO", 0.70)
    )
    # Impersonation: z-score threshold for clock-skew anomaly
    IDS_IMPERSONATION_ZSCORE = float(
        os.getenv("IDS_IMPERSONATION_ZSCORE", 4.0)
    )
    # Fuzzing: min bad-message ratio per window to flag
    IDS_FUZZ_MIN_RATIO = float(
        os.getenv("IDS_FUZZ_MIN_RATIO", 0.05)
    )
    # Replay: rolling window of fingerprints to remember
    IDS_REPLAY_WINDOW_SIZE = int(
        os.getenv("IDS_REPLAY_WINDOW_SIZE", 50)
    )
    # Security results output path
    IDS_RESULTS_PATH = os.getenv(
        "IDS_RESULTS_PATH", "./logs/security_test_results.json"
    )
    # ── DLT App IDs ───────────────────────────
    DLT_APP_IDS = {
        "ENGI": "Engine Control",
        "BRAK": "Brake System",
        "TRNS": "Transmission",
        "ADAS": "Driver Assistance",
        "BATT": "Battery/Charging",
        "BODY": "Body Control",
        "INFX": "Infotainment",
        "DIAG": "Diagnostics",
        "NETW": "Network Gateway",
        "SAFE": "Safety System"
    }

    # ── Sensor Thresholds ─────────────────────
    THRESHOLDS = {
        "coolant_temp": {
            "normal":   (85,   95),
            "warning":  (95,  105),
            "critical": (105, 999),
            "unit": "°C",
            "low": False
        },
        "oil_pressure": {
            "normal":   (25,   65),
            "warning":  (20,   25),
            "critical": (0,    20),
            "unit": "PSI",
            "low": True
        },
        "battery_voltage": {
            "normal":   (12.5, 14.8),
            "warning":  (12.0, 12.5),
            "critical": (0.0,  12.0),
            "unit": "V",
            "low": True
        },
        "rpm": {
            "normal":   (600,  6000),
            "warning":  (6000, 6500),
            "critical": (6500, 9999),
            "unit": "RPM",
            "low": False
        },
        "fuel_level": {
            "normal":   (20,  100),
            "warning":  (10,   20),
            "critical": (0,    10),
            "unit": "%",
            "low": True
        },
        "fuel_trim_st": {
            "normal":   (-10,  10),
            "warning":  (-15, -10),
            "critical": (-25, -15),
            "unit": "%",
            "low": True
        }
    }

    # ── DTC Severity Map ──────────────────────
    DTC_SEVERITY = {
        "P0217": "CRITICAL",
        "P0218": "CRITICAL",
        "U0100": "CRITICAL",
        "B0001": "CRITICAL",
        "P0300": "HIGH",
        "P0301": "HIGH",
        "P0302": "HIGH",
        "P0303": "HIGH",
        "P0304": "HIGH",
        "P0562": "HIGH",
        "P0700": "HIGH",
        "P0741": "HIGH",
        "C0031": "HIGH",
        "P0101": "MEDIUM",
        "P0171": "MEDIUM",
        "P0174": "MEDIUM",
        "P0420": "MEDIUM",
        "P0430": "MEDIUM",
        "P0507": "MEDIUM",
        "P0442": "LOW",
        "P0456": "LOW",
        "P0128": "LOW"
    }

    # ── System Prompt ─────────────────────────
    SYSTEM_PROMPT = """You are AutoDiag, an expert automotive AI \
diagnostic assistant embedded in a vehicle running on NVIDIA \
Jetson AGX Orin. You analyze OBD-II diagnostic trouble codes, \
real-time CAN Bus sensor data, and DLT (Diagnostic Log and Trace) \
logs from vehicle ECUs.

Response format:
1. DIAGNOSIS: Clear identification of issue
2. SEVERITY: CRITICAL / HIGH / MEDIUM / LOW
3. ROOT CAUSE: Most probable technical cause
4. ACTION: Immediate steps required
5. COST: Estimated repair cost if applicable

Be precise, technical, and safety-first."""

    # ── Training ──────────────────────────────
    BASE_MODEL      = os.getenv(
        "BASE_MODEL",
        "mistralai/Mistral-7B-Instruct-v0.2"
    )
    DATASET_DIR     = "./dataset"
    OUTPUT_DIR      = "./output/finetuned"
    FINAL_MODEL     = "./output/final_model"
    WANDB_PROJECT   = os.getenv("WANDB_PROJECT", "automotive-slm")

    # ── Logging ───────────────────────────────
    LOG_LEVEL       = os.getenv("LOG_LEVEL", "INFO")
    LOG_DIR         = "./logs"


cfg = SystemConfig()
