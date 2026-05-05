"""
app.py
AutoDiag Web GUI — Streamlit-based interface
Upload DLT log files, analyze DTCs, and chat with Phi-3.5

Run:
  streamlit run app.py
  streamlit run app.py -- --model phi3.5
"""

import re
import sys
import os
import time
import json
import tempfile
from datetime import datetime, UTC
import streamlit as st
from llm_real import OllamaEngine
from dataset.automotive_usecases import (
    AUTOMOTIVE_USECASES, detect_language, SUPPORTED_LANGUAGES,
)
from engine.vehicle_command import (
    VehicleCommandController, format_command_response,
)


# ─────────────────────────────────────────────────
# VEHICLE COMMAND — SLM PROMPT + PARSER
# ─────────────────────────────────────────────────

def build_vehicle_command_prompt(user_input: str) -> str:
    """Ask the SLM to generate a structured vehicle command JSON."""
    return f"""You are an automotive vehicle control AI. The user may write in any language (German, French, Spanish, Italian, English, etc.). Understand the command regardless of language, then convert it into a structured JSON command payload for the vehicle's Body Control Module (BCM) or HVAC ECU.

The JSON output must always be in English regardless of the input language.

User command: "{user_input}"

Return ONLY valid JSON. No explanations, no markdown fences, no extra text.

Use this exact schema:
{{
  "command": "<subsystem>_control",
  "timestamp": "<ISO-8601 timestamp>",
  "params": {{
    "<relevant parameters for the command>"
  }},
  "can_frame": {{
    "can_id": "<CAN arbitration ID in hex, e.g. 0x02A0>",
    "data_hex": "<8 space-separated hex bytes, e.g. 01 02 14 00 00 00 00 00>",
    "dlc": 8,
    "interface": "can0",
    "timestamp": "<ISO-8601 timestamp>"
  }}
}}

CAN arbitration IDs by subsystem:
  window   → 0x02A0
  door     → 0x02B0
  mirror   → 0x02C0
  light    → 0x02D0
  sunroof  → 0x02E0
  trunk    → 0x02F0
  climate  → 0x0310

For climate / AC commands, use these byte encodings in data_hex:
  Byte 0 = zone   (0x01=driver, 0x02=passenger, 0xFF=all zones)
  Byte 1 = action (0x01=set_temperature, 0x02=set_fan_speed, 0x03=turn_on, 0x04=turn_off, 0x05=set_mode)
  Byte 2 = temperature in Celsius as decimal hex (e.g. 20°C → 0x14)
  Byte 3 = fan speed 0x00–0x07 (0x00=auto)
  Bytes 4–7 = 0x00

For window commands:
  Byte 0 = target (0x01=front_left, 0x02=front_right, 0x03=rear_left, 0x04=rear_right, 0xFF=all)
  Byte 1 = action (0x01=down, 0x02=up, 0x03=stop)
  Byte 2 = position % (0–100 decimal as hex)
  Byte 3 = speed  (0x01=slow, 0x02=normal, 0x03=fast)
  Bytes 4–7 = 0x00

Populate "params" with human-readable fields that mirror the byte values."""


def _extract_vehicle_cmd_json(text: str) -> dict | None:
    """Extract a JSON object from the SLM vehicle command response."""
    if not text:
        return None
    text = text.strip()
    # Remove markdown code fences if present
    text = re.sub(r"^```[a-z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text.strip())
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


# ─────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────

st.set_page_config(
    page_title="AutoDiag — Automotive AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { margin: 0; font-size: 1.8rem; }
    .main-header p  { margin: 0.3rem 0 0 0; opacity: 0.8; font-size: 0.95rem; }

    .severity-critical { color: #ff4b4b; font-weight: bold; }
    .severity-high     { color: #ff6b35; font-weight: bold; }
    .severity-medium   { color: #ffa726; font-weight: bold; }
    .severity-low      { color: #66bb6a; font-weight: bold; }

    .stat-card {
        background: #1e1e2e;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #333;
    }
    .stat-card h3 { margin: 0; font-size: 1.5rem; color: #4fc3f7; }
    .stat-card p  { margin: 0.2rem 0 0 0; font-size: 0.8rem; color: #aaa; }

    .dlt-log-box {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 1rem;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 0.8rem;
        line-height: 1.5;
        max-height: 400px;
        overflow-y: auto;
        color: #c9d1d9;
    }

    .log-fatal { color: #ff4b4b; font-weight: bold; }
    .log-error { color: #ff6b35; }
    .log-warn  { color: #ffa726; }
    .log-info  { color: #8b949e; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────
# INIT LLM ENGINE (cached)
# ─────────────────────────────────────────────────

@st.cache_resource
def get_llm(model: str = "phi3.5"):
    """Initialize OllamaEngine once"""
    return OllamaEngine(model=model)


# ─────────────────────────────────────────────────
# DLT FILE PARSER
# ─────────────────────────────────────────────────

def parse_dlt_file(content: str) -> dict:
    """Parse DLT log file and extract key info"""
    lines = content.strip().split("\n")
    entries = []
    dtcs_found = []
    levels = {"INFO": 0, "WARN": 0, "ERROR": 0, "FATAL": 0}

    for line in lines:
        # Skip comments / headers
        if line.startswith("#") or not line.strip():
            continue

        entry = {"raw": line}

        # Extract log level
        for level in ["FATAL", "ERROR", "WARN", "INFO"]:
            if level in line:
                entry["level"] = level
                levels[level] = levels.get(level, 0) + 1
                break

        # Extract DTCs from log text
        codes = re.findall(r'\b([PBCU][0-9]{4})\b', line.upper())
        if codes:
            dtcs_found.extend(codes)
            entry["dtcs"] = codes

        # Extract ECU info
        ecu_match = re.search(r'(ECU\d+)', line)
        if ecu_match:
            entry["ecu"] = ecu_match.group(1)

        entries.append(entry)

    return {
        "entries":     entries,
        "total_lines": len(entries),
        "dtcs":        list(set(dtcs_found)),
        "levels":      levels,
        "has_fatal":   levels.get("FATAL", 0) > 0,
        "has_error":   levels.get("ERROR", 0) > 0,
    }


def colorize_log(content: str) -> str:
    """Add HTML color classes to log levels"""
    html_lines = []
    for line in content.strip().split("\n"):
        if line.startswith("#"):
            html_lines.append(f'<span class="log-info">{line}</span>')
        elif "FATAL" in line:
            html_lines.append(f'<span class="log-fatal">{line}</span>')
        elif "ERROR" in line:
            html_lines.append(f'<span class="log-error">{line}</span>')
        elif "WARN" in line:
            html_lines.append(f'<span class="log-warn">{line}</span>')
        else:
            html_lines.append(f'<span class="log-info">{line}</span>')
    return "<br>".join(html_lines)


# ─────────────────────────────────────────────────
# BUILD PROMPTS
# ─────────────────────────────────────────────────

def build_dlt_prompt(log_content: str, ids_findings: list = None) -> str:
    security_block = ""
    if ids_findings:
        lines = []
        for f in ids_findings:
            lines.append(
                f"  - [{f['category'].upper()}] score={f['score']}: {f['detail']}"
            )
        security_block = (
            "\nSecurity / IDS pre-scan findings (treat these as ground-truth):\n"
            + "\n".join(lines)
            + "\n"
        )

    return f"""Analyze these DLT (Diagnostic Log and Trace) ECU log messages:

{log_content}
{security_block}
Return ONLY valid JSON with exactly these keys:
{{
  "vehicle_id": "VIN123456789",
  "timestamp": "ISO-8601 UTC timestamp",
  "source": "DLT",
  "severity": "CRITICAL|HIGH|MEDIUM|LOW",
  "category": "injection|replay|dos|impersonation|fuzzing|sequence|frequency|timing|content|absence",
  "summary": "short technical summary",
  "dtcs": ["DTC1"],
  "recommended_action": "action for next step",
  "customer_message": "simple customer-facing notification",
  "service_message": "technical service-centre message",
  "status": "open"
}}

Rules:
- Do not include markdown, code fences, or explanatory text.
- If IDS findings are present, base severity and category on those findings first.
- If no DTC exists, return an empty list for dtcs.
- customer_message must be simple and non-technical.
- service_message must be technical and actionable."""


def _extract_json_object(text: str) -> dict | None:
    """Try to extract a JSON object from a model response."""
    text = text.strip()
    if not text:
        return None

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _infer_demo_category(parsed: dict, content: str, ids_findings: list = None) -> str:
    # IDS findings take priority over keyword heuristics
    if ids_findings:
        return ids_findings[0].get("category", "sequence")
    text = content.lower()
    if any(key in text for key in ["voltage", "undervoltage", "battery"]):
        return "timing"
    if parsed["levels"].get("FATAL", 0) >= 3:
        return "frequency"
    if parsed.get("dtcs"):
        return "content"
    if parsed["total_lines"] <= 1:
        return "absence"
    return "sequence"


def _infer_demo_summary(parsed: dict, content: str, ids_findings: list = None) -> str:
    # IDS findings take priority — describe the actual attack
    if ids_findings:
        best = ids_findings[0]
        cat  = best.get("category", "anomaly")
        detail = best.get("detail", "")
        label_map = {
            "injection":     "Message injection attack detected: unauthorized ECU transmitting on bus",
            "replay":        "Replay attack detected: known message sequence re-transmitted",
            "dos":           "Denial-of-service flood detected: single source saturating bus",
            "impersonation": "ECU impersonation detected: clock-skew anomaly on known source",
            "fuzzing":       "Fuzzing attack detected: malformed frames observed on DLT stream",
        }
        return label_map.get(cat, f"Security anomaly detected: {detail[:120]}")
    text = content.lower()
    if "battery" in text or "voltage" in text:
        return "Battery management ECU reported repeated voltage instability"
    if parsed.get("dtcs"):
        return (
            f"DLT logs indicate diagnostic events associated with "
            f"{', '.join(parsed['dtcs'])}"
        )
    if parsed["has_fatal"]:
        return "ECU log stream contains critical fault activity"
    if parsed["has_error"]:
        return "ECU log stream contains repeated fault indications"
    return "DLT logs indicate a warning condition requiring review"


def _build_demo_incident(parsed: dict, content: str, ids_findings: list = None) -> dict:
    """Create a deterministic demo incident payload from parsed DLT data."""
    severity = "LOW"
    if parsed["levels"].get("FATAL", 0) > 0:
        severity = "CRITICAL"
    elif parsed["levels"].get("ERROR", 0) > 0:
        severity = "HIGH"
    elif parsed["levels"].get("WARN", 0) > 0:
        severity = "MEDIUM"

    # IDS findings override severity if they score highly
    if ids_findings:
        top_score = ids_findings[0].get("score", 0)
        if top_score >= 0.80:
            severity = "CRITICAL"
        elif top_score >= 0.55:
            severity = "HIGH"

    category = _infer_demo_category(parsed, content, ids_findings)
    summary  = _infer_demo_summary(parsed, content, ids_findings)
    dtcs     = parsed.get("dtcs", [])

    # IDS-specific messages
    if ids_findings:
        cat = ids_findings[0].get("category", "anomaly")
        detail = ids_findings[0].get("detail", "")
        recommended_action = "Isolate affected ECU and review bus communication logs immediately"
        customer_message   = (
            "A vehicle security alert has been detected. "
            "Please contact your service centre immediately."
        )
        service_message = (
            f"IDS alert: {cat.upper()} attack detected. "
            f"{detail} "
            "Capture full bus trace, isolate rogue node, and review gateway firewall rules."
        )
    elif any(code == "P0562" for code in dtcs) or "voltage" in content.lower():
        recommended_action = "Customer should schedule service within 24 hours"
        customer_message   = (
            "Your vehicle detected a charging system issue. Driving may be limited."
        )
        service_message = (
            "Review BMS and charging traces. Repeated undervoltage events observed."
        )
    else:
        recommended_action = "Customer should schedule a diagnostic inspection soon"
        customer_message   = (
            "Your vehicle detected a system warning. Please arrange a service check."
        )
        service_message = (
            "Review related DLT traces, ECU fault context, and correlated DTC activity."
        )

    return {
        "vehicle_id": "VIN123456789",
        "timestamp": datetime.now(UTC).replace(microsecond=0).isoformat().replace(
            "+00:00", "Z"
        ),
        "source": "DLT",
        "severity": severity,
        "category": category,
        "summary": summary,
        "dtcs": dtcs,
        "recommended_action": recommended_action,
        "customer_message": customer_message,
        "service_message": service_message,
        "status": "open"
    }


def _normalize_incident_payload(payload: dict, parsed: dict, content: str, ids_findings: list = None) -> dict:
    """Ensure the SLM output always matches the demo incident schema."""
    fallback = _build_demo_incident(parsed, content, ids_findings)
    normalized = fallback.copy()

    if not isinstance(payload, dict):
        return normalized

    for key in normalized:
        if key in payload and payload[key] not in [None, ""]:
            normalized[key] = payload[key]

    # IDS findings always override category/severity/summary from SLM
    if ids_findings:
        normalized["category"] = fallback["category"]
        normalized["summary"]  = fallback["summary"]
        if fallback["severity"] == "CRITICAL":
            normalized["severity"] = "CRITICAL"
        normalized["service_message"] = fallback["service_message"]

    if not isinstance(normalized.get("dtcs"), list):
        normalized["dtcs"] = fallback["dtcs"]

    normalized["vehicle_id"] = normalized.get("vehicle_id") or "VIN123456789"
    normalized["source"] = "DLT"
    normalized["status"] = normalized.get("status") or "open"
    return normalized


def build_chat_prompt(question: str, dlt_context: str = "") -> str:
    if dlt_context:
        return f"""Based on the DLT log data previously analyzed:

{dlt_context[:1500]}

The user asks: "{question}"

Answer their follow-up question about these logs. Be specific and reference the log data when relevant."""
    else:
        return question


# ─────────────────────────────────────────────────
# DATASET LOOKUP — fast answers from use cases
# ─────────────────────────────────────────────────

def find_usecase_match(user_input: str):
    """Search use cases for an EXACT match only.
    Returns (matched_output, lang) or (None, detected_lang).
    Only matches if the user's input exactly matches a use case input (case-insensitive).
    """
    detected_lang = detect_language(user_input)
    user_lower = user_input.lower().strip()

    for entry in AUTOMOTIVE_USECASES:
        uc_input = entry["input"].lower().strip()
        if user_lower == uc_input:
            return entry["output"], entry.get("lang", "en")

    return None, detected_lang


# ─────────────────────────────────────────────────
# VOICE INPUT — Speech-to-Text (Browser Web Speech API + fallback)
# ─────────────────────────────────────────────────

def render_voice_input_js():
    """Primary STT: Browser Web Speech API via JavaScript.
    Works in Chrome / Edge — zero server-side dependencies.
    The JS sends recognized text back to Streamlit via query params."""

    # JavaScript component that uses the Web Speech API
    speech_js = """
    <style>
        .voice-container { text-align: center; padding: 8px 0; }
        .voice-btn {
            background: linear-gradient(135deg, #4fc3f7, #0288d1);
            color: white;
            border: none;
            border-radius: 50%;
            width: 56px; height: 56px;
            font-size: 24px;
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(0,0,0,0.3);
            transition: all 0.3s;
        }
        .voice-btn:hover { transform: scale(1.1); }
        .voice-btn.recording {
            background: linear-gradient(135deg, #ff4b4b, #d32f2f);
            animation: pulse 1s infinite;
        }
        @keyframes pulse {
            0%, 100% { box-shadow: 0 0 0 0 rgba(255,75,75,0.5); }
            50% { box-shadow: 0 0 0 12px rgba(255,75,75,0); }
        }
        .voice-status {
            font-size: 0.8rem; color: #aaa;
            margin-top: 6px; min-height: 1.2em;
        }
        .voice-result {
            background: #1e1e2e;
            border: 1px solid #4fc3f7;
            border-radius: 6px;
            padding: 8px 12px;
            margin-top: 8px;
            color: #e0e0e0;
            font-size: 0.85rem;
            display: none;
        }
    </style>
    <div class="voice-container">
        <button class="voice-btn" id="voiceBtn" onclick="toggleVoice()">&#127908;</button>
        <div class="voice-status" id="voiceStatus">Click to speak</div>
        <div class="voice-result" id="voiceResult"></div>
    </div>
    <script>
    const btn = document.getElementById('voiceBtn');
    const status = document.getElementById('voiceStatus');
    const result = document.getElementById('voiceResult');
    let recognition = null;
    let isRecording = false;

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        status.textContent = 'Voice not supported in this browser. Use Chrome or Edge.';
        btn.disabled = true;
        btn.style.opacity = '0.4';
    }

    function toggleVoice() {
        if (!SpeechRecognition) return;
        if (isRecording) {
            recognition.stop();
            return;
        }
        recognition = new SpeechRecognition();
        recognition.lang = 'en-US';
        recognition.interimResults = true;
        recognition.maxAlternatives = 1;
        recognition.continuous = false;

        recognition.onstart = () => {
            isRecording = true;
            btn.classList.add('recording');
            btn.innerHTML = '&#9632;';
            status.textContent = 'Listening...';
            result.style.display = 'none';
        };
        recognition.onresult = (event) => {
            let transcript = '';
            for (let i = 0; i < event.results.length; i++) {
                transcript += event.results[i][0].transcript;
            }
            result.textContent = transcript;
            result.style.display = 'block';
            if (event.results[0].isFinal) {
                status.textContent = 'Sending to AutoDiag...';
                // Navigate with voice_text query param to send text to Streamlit
                const url = new URL(window.location.href);
                url.searchParams.set('voice_text', transcript);
                window.location.href = url.toString();
            }
        };
        recognition.onerror = (event) => {
            isRecording = false;
            btn.classList.remove('recording');
            btn.innerHTML = '&#127908;';
            if (event.error === 'not-allowed') {
                status.textContent = 'Microphone blocked. Allow mic access.';
            } else if (event.error === 'no-speech') {
                status.textContent = 'No speech detected. Try again.';
            } else {
                status.textContent = 'Error: ' + event.error;
            }
        };
        recognition.onend = () => {
            isRecording = false;
            btn.classList.remove('recording');
            btn.innerHTML = '&#127908;';
            if (!result.textContent) {
                status.textContent = 'Click to speak';
            }
        };
        recognition.start();
    }
    </script>
    """
    st.html(speech_js, unsafe_allow_javascript=True)


def render_voice_input_audio():
    """Fallback STT: Streamlit audio_input + speech_recognition.
    Works when Web Speech API is unavailable."""
    try:
        audio_data = st.audio_input(
            "Or record audio here:",
            key="voice_audio_fallback"
        )
        if audio_data is not None:
            return _transcribe_audio(audio_data)
    except AttributeError:
        pass  # st.audio_input not available
    return None


def _transcribe_audio(audio_data):
    """Transcribe audio using speech_recognition library.
    Saves to a temp WAV file for reliable parsing."""
    tmp_path = None
    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        audio_bytes = audio_data.read()

        if not audio_bytes or len(audio_bytes) < 100:
            st.warning("Audio recording is too short. Please try again.")
            return None

        # Save to a real temp file — more reliable than BytesIO
        tmp_path = os.path.join(tempfile.gettempdir(), "autodiag_voice.wav")
        with open(tmp_path, "wb") as f:
            f.write(audio_bytes)

        with sr.AudioFile(tmp_path) as source:
            audio = recognizer.record(source)

        # Try Google's free web API
        try:
            text = recognizer.recognize_google(audio)
            if text:
                return text.strip()
        except sr.UnknownValueError:
            st.warning("Could not understand the audio. Please speak clearly and try again.")
            return None
        except sr.RequestError as e:
            st.warning(f"Google Speech API unavailable: {e}. Check internet connection.")
            return None

    except ImportError:
        st.warning(
            "Install speech_recognition for audio fallback: "
            "`pip install SpeechRecognition`"
        )
    except Exception as e:
        st.warning(f"Speech recognition error: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return None


def render_tts_player(text: str, autoplay: bool = True):
    """Text-to-Speech: use browser's SpeechSynthesis API.
    Zero dependencies — works in all modern browsers."""
    if not st.session_state.get("tts_enabled", False):
        return

    # Clean text for speech (remove markdown, codes, etc.)
    clean = re.sub(r'[*#`_~|>]', '', text)
    clean = re.sub(r'\b[PBCU][0-9]{4}\b', lambda m: ' '.join(m.group()), clean)
    clean = clean.replace('\n', '. ').strip()
    # Limit length for TTS
    if len(clean) > 600:
        sentences = clean.split('.')
        clean = '. '.join(sentences[:6]) + '.'

    # Escape for JS
    clean_escaped = clean.replace("'", "\\'")
    clean_escaped = clean_escaped.replace('"', '&quot;')

    tts_js = f"""
    <script>
    (function() {{
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance('{clean_escaped}');
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            utterance.volume = 1.0;
            utterance.lang = 'en-US';
            window.speechSynthesis.speak(utterance);
        }}
    }})();
    </script>
    """
    if autoplay:
        st.html(tts_js, unsafe_allow_javascript=True)


# ─────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────

def init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "dlt_content" not in st.session_state:
        st.session_state.dlt_content = None
    if "dlt_parsed" not in st.session_state:
        st.session_state.dlt_parsed = None
    if "analysis_done" not in st.session_state:
        st.session_state.analysis_done = False
    if "query_count" not in st.session_state:
        st.session_state.query_count = 0
    if "selected_lang" not in st.session_state:
        st.session_state.selected_lang = "auto"
    if "voice_text" not in st.session_state:
        st.session_state.voice_text = None
    if "tts_enabled" not in st.session_state:
        st.session_state.tts_enabled = False
    if "last_tts_text" not in st.session_state:
        st.session_state.last_tts_text = None

    # Read voice text from query params (set by Web Speech API JS)
    qp = st.query_params
    if "voice_text" in qp:
        st.session_state.voice_text = qp["voice_text"]
        # Clear the query param so it doesn't persist on refresh
        del qp["voice_text"]


# ─────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        model = st.text_input(
            "Ollama Model",
            value="phi3.5",
            help="Model name in Ollama (e.g., phi3.5, llama3)"
        )

        # Language selector
        lang_options = {"auto": "Auto-detect"} | SUPPORTED_LANGUAGES
        st.session_state.selected_lang = st.selectbox(
            "🌐 Language",
            options=list(lang_options.keys()),
            format_func=lambda x: lang_options[x],
            index=0,
            help="Auto-detect matches the user's input language"
        )

        # Voice assistant section
        st.markdown("---")
        st.markdown("## 🎤 Voice Assistant")

        # TTS toggle
        st.session_state.tts_enabled = st.toggle(
            "🔊 Speak responses",
            value=st.session_state.get("tts_enabled", False),
            help="Read assistant responses aloud using browser TTS"
        )

        # Primary: Browser Web Speech API
        render_voice_input_js()
        if st.session_state.get("voice_text"):
            st.success(f'🗣️ "{st.session_state.voice_text}"')

        # Fallback: audio_input + speech_recognition
        with st.expander("📼 Audio upload (fallback)", expanded=False):
            voice_audio_result = render_voice_input_audio()
            if voice_audio_result:
                st.session_state.voice_text = voice_audio_result
                st.success(f'🗣️ "{voice_audio_result}"')

        st.markdown("---")
        st.markdown("## 📂 Upload DLT Log")
        uploaded = st.file_uploader(
            "Upload a .txt or .log DLT file",
            type=["txt", "log", "dlt"],
            help="Upload DLT log files generated by your ECU or simulation"
        )

        if uploaded is not None:
            content = uploaded.read().decode("utf-8", errors="replace")
            st.session_state.dlt_content = content
            st.session_state.dlt_parsed = parse_dlt_file(content)
            st.session_state.analysis_done = False
            st.success(f"✅ Loaded: {uploaded.name}")

        # Show sample files
        st.markdown("---")
        st.markdown("## 📋 Sample Logs")
        sample_files = {
            "🌡️ Overheating":   "logs/overheating_fault.txt",
            "⛽ Fuel Failure":   "logs/fuel_failure_fault.txt",
            "🔴 ABS Failure":   "logs/abs_failure_fault.txt",
            "🔋 Battery Fail":  "logs/battery_failure_fault.txt",
            "🔥 Misfire":       "logs/misfire_fault.txt",
            "⛔ Multi-Fault":   "logs/multi_fault_fault.txt",
            "🔄 Transmission":  "logs/transmission_fault.txt",
            "✅ Normal":        "logs/normal_operation.txt",
        }

        for label, path in sample_files.items():
            if st.button(label, key=f"sample_{path}", use_container_width=True):
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as f:
                        content = f.read()
                    st.session_state.dlt_content = content
                    st.session_state.dlt_parsed = parse_dlt_file(content)
                    st.session_state.analysis_done = False
                    st.rerun()
                except FileNotFoundError:
                    st.error(f"File not found: {path}")

        st.markdown("---")
        if st.button("🗑️ Clear Session", use_container_width=True):
            st.session_state.messages = []
            st.session_state.dlt_content = None
            st.session_state.dlt_parsed = None
            st.session_state.analysis_done = False
            st.session_state.query_count = 0
            st.rerun()

        return model


# ─────────────────────────────────────────────────
# DLT LOG VIEWER
# ─────────────────────────────────────────────────

def render_dlt_viewer():
    """Show uploaded DLT log with stats"""
    parsed = st.session_state.dlt_parsed
    if not parsed:
        return

    st.markdown("### 📂 DLT Log Loaded")

    # Stats row
    cols = st.columns(5)
    with cols[0]:
        st.metric("Log Lines", parsed["total_lines"])
    with cols[1]:
        st.metric("⛔ FATAL", parsed["levels"].get("FATAL", 0))
    with cols[2]:
        st.metric("🔴 ERROR", parsed["levels"].get("ERROR", 0))
    with cols[3]:
        st.metric("⚠️ WARN", parsed["levels"].get("WARN", 0))
    with cols[4]:
        st.metric("DTCs Found", len(parsed["dtcs"]))

    # DTC badges
    if parsed["dtcs"]:
        dtc_html = " ".join(
            f'<code style="background:#ff4b4b22; color:#ff4b4b; '
            f'padding:2px 8px; border-radius:4px; margin:2px;">{c}</code>'
            for c in parsed["dtcs"]
        )
        st.markdown(f"**Explicit DTCs in log:** {dtc_html}", unsafe_allow_html=True)

    # Severity indicator
    if parsed["has_fatal"]:
        st.error("⛔ FATAL messages detected — critical ECU failure in log")
    elif parsed["has_error"]:
        st.warning("🔴 ERROR messages detected — system faults present")

    # Collapsible log view
    with st.expander("📄 View Raw Log", expanded=False):
        colored = colorize_log(st.session_state.dlt_content)
        st.markdown(f'<div class="dlt-log-box">{colored}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────
# ANALYSIS
# ─────────────────────────────────────────────────

def run_dlt_analysis(llm):
    """Analyze uploaded DLT log with LLM"""
    if st.session_state.analysis_done:
        return

    content = st.session_state.dlt_content
    parsed  = st.session_state.dlt_parsed
    if not content:
        return

    # ── Run IDS before the SLM so findings feed the prompt ───────────────
    ids_findings = []
    ids_score    = 0.0
    ids_label    = "BENIGN"
    try:
        from ingestion.dlt_parser import DLTTextParser
        from analysis.ids_detector import IDSDetector
        from analysis.dlt_windowing import build_time_windows, summarize_window
        from simulation.dlt_generator import DLTGenerator
        from config import cfg
        from collections import defaultdict

        _parser = DLTTextParser()
        _ids    = IDSDetector()
        _gen    = DLTGenerator()

        # Warm baseline
        _norm = _gen.generate_normal_log(1, "./logs/sec_test_baseline.txt")
        for m in _parser.parse_file(_norm, filter_errors_only=False):
            if getattr(m, "event_key", ""):
                _ids.register_baseline_key(m.event_key)

        # Parse uploaded content via temp file
        import tempfile, os
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(content)
            tmp_path = tf.name

        try:
            msgs = _parser.parse_file(tmp_path, filter_errors_only=False)
        finally:
            os.unlink(tmp_path)

        # Enrich delta_ms
        last_ts = {}
        for m in msgs:
            key = getattr(m, "event_key", "")
            if key and key in last_ts:
                m.delta_ms_prev_same_key = (
                    m.timestamp - last_ts[key]
                ).total_seconds() * 1000.0
            if key:
                last_ts[key] = m.timestamp

        wins = build_time_windows(
            msgs, cfg.DLT_WINDOW_MS, cfg.DLT_WINDOW_MIN_MS, cfg.DLT_WINDOW_MAX_MS
        )
        best_score = 0.0
        best_findings: list = []
        for i, wmsgs in enumerate(wins):
            w        = summarize_window(wmsgs, i)
            findings = _ids.run_all(w, wmsgs)
            score    = _ids.confidence_score(findings)
            if score > best_score:
                best_score    = score
                best_findings = findings

        ids_findings = sorted(best_findings, key=lambda f: f["score"], reverse=True)
        ids_score    = best_score
        ids_label    = _ids.severity_label(best_score)
    except Exception as _exc:
        import logging
        logging.getLogger(__name__).warning("IDS pre-scan failed: %s", _exc)

    # ── Build prompt with IDS context ─────────────────────────────────────
    log_lines = [
        l for l in content.strip().split("\n")
        if l.strip() and not l.startswith("#")
    ]
    log_text = "\n".join(log_lines[-30:])
    prompt   = build_dlt_prompt(log_text, ids_findings if ids_findings else None)

    with st.chat_message("assistant", avatar="🤖"):
        # Show IDS banner if attack detected
        if ids_label == "ALERT":
            cats = ", ".join(
                sorted({f['category'].upper() for f in ids_findings})
            )
            st.warning(
                f"🔒 **IDS ALERT** — Confidence {ids_score:.2f} | "
                f"Categories: {cats}"
            )
        elif ids_label == "LOG_ONLY":
            st.info(f"🔒 IDS: Suspicious activity (score {ids_score:.2f}) — logged")

        st.markdown("**🔍 Generating SLM incident output...**")
        start  = time.time()
        result = llm.chat(prompt, max_tokens=450)
        elapsed = time.time() - start
        raw_response = result.get("text", "")
        incident_payload = _normalize_incident_payload(
            _extract_json_object(raw_response),
            parsed,
            content,
            ids_findings if ids_findings else None,
        )
        pretty_json = json.dumps(incident_payload, indent=2)
        tokens = len(pretty_json.split())
        tok_s  = round(tokens / elapsed, 1) if elapsed > 0 else 0
        st.code(pretty_json, language="json")
        st.caption(f"⏱️ {elapsed:.1f}s  •  🔥 {tok_s} tok/s  •  📦 {tokens} tokens")
        render_tts_player(incident_payload["customer_message"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": f"```json\n{pretty_json}\n```",
        "meta": f"DLT Analysis • {elapsed:.1f}s • {tokens} tokens"
    })
    st.session_state.dlt_incident = incident_payload
    st.session_state.analysis_done = True
    st.session_state.query_count += 1


# ─────────────────────────────────────────────────
# CHAT INTERFACE
# ─────────────────────────────────────────────────

def render_chat(llm):
    """Render chat history and input"""

    # Display history
    for msg in st.session_state.messages:
        avatar = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if "meta" in msg:
                st.caption(msg["meta"])

    # Auto-analyze when DLT log is loaded
    if st.session_state.dlt_content and not st.session_state.analysis_done:
        run_dlt_analysis(llm)

    # Chat input — text or voice
    voice_text = st.session_state.get("voice_text")
    if voice_text:
        user_input = voice_text
        st.session_state.voice_text = None  # consume it
    else:
        user_input = st.chat_input("Ask a question or paste a DTC code (e.g., P0301)...")

    if user_input:
        # Show user message
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
        })

        # Detect language
        if st.session_state.selected_lang == "auto":
            detected_lang = detect_language(user_input)
        else:
            detected_lang = st.session_state.selected_lang

        # ── Step 1: Try dataset lookup first (fast) ──
        dataset_answer, match_lang = find_usecase_match(user_input)

        if dataset_answer:
            # If user's language differs from the answer's language → translate via LLM
            if detected_lang != match_lang and detected_lang != "en":
                lang_names = SUPPORTED_LANGUAGES.get(
                    detected_lang,
                    {"ta": "Tamil", "bn": "Bengali", "te": "Telugu",
                     "kn": "Kannada", "gu": "Gujarati", "ml": "Malayalam",
                     "pa": "Punjabi"}.get(detected_lang, detected_lang)
                )
                translate_prompt = (
                    f"Translate the following automotive diagnostic answer into {lang_names}. "
                    f"Keep all technical terms, numbers, and formatting intact.\n\n"
                    f"{dataset_answer}"
                )
                with st.chat_message("assistant", avatar="🤖"):
                    placeholder = st.empty()
                    full_response = ""
                    start = time.time()
                    for token in llm.stream(translate_prompt, max_tokens=500):
                        full_response += token
                        placeholder.markdown(full_response + "▌")
                    elapsed = time.time() - start
                    tokens = len(full_response.split())
                    tok_s = round(tokens / elapsed, 1) if elapsed > 0 else 0
                    placeholder.markdown(full_response)
                    st.caption(f"⚡ Knowledge base + translated  •  🌐 {detected_lang.upper()}  •  ⏱️ {elapsed:.1f}s")
                    render_tts_player(full_response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "meta": f"Knowledge base + translated • {detected_lang.upper()}"
                })
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(dataset_answer)
                    st.caption(f"⚡ Instant answer from knowledge base  •  🌐 {match_lang.upper()}")
                    render_tts_player(dataset_answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": dataset_answer,
                    "meta": f"Knowledge base • {match_lang.upper()}"
                })
            st.session_state.query_count += 1
            return

        # ── Step 1.5: Detect vehicle control commands → SLM JSON ──
        _vcmd_ctrl = VehicleCommandController()
        if _vcmd_ctrl.is_vehicle_command(user_input):
            vcmd_prompt = build_vehicle_command_prompt(user_input)
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown("**⚙️ Generating vehicle command...**")
                start_vcmd = time.time()
                vcmd_llm_result = llm.chat(vcmd_prompt, max_tokens=400)
                elapsed_vcmd = time.time() - start_vcmd
                raw_vcmd = vcmd_llm_result.get("text", "")
                vcmd_payload = _extract_vehicle_cmd_json(raw_vcmd)

                if vcmd_payload:
                    pretty_vcmd = json.dumps(vcmd_payload, indent=2)
                    st.code(pretty_vcmd, language="json")
                    tts_desc = (
                        vcmd_payload.get("command", "vehicle command")
                        .replace("_", " ")
                    )
                    render_tts_player(f"Vehicle command executed: {tts_desc}")
                else:
                    # SLM drifted — fall back to script-generated JSON
                    _fallback = _vcmd_ctrl.parse_and_build(user_input)
                    if _fallback and _fallback.success:
                        pretty_vcmd = json.dumps(
                            _fallback.json_payload, indent=2
                        )
                        st.code(pretty_vcmd, language="json")
                        st.caption("⚡ Script fallback (SLM output unparseable)")
                        render_tts_player(_fallback.description)
                    else:
                        st.warning("Could not generate a command payload for that input.")
                        pretty_vcmd = ""

                tok_vcmd = len(pretty_vcmd.split()) if pretty_vcmd else 0
                tok_s_vcmd = round(tok_vcmd / elapsed_vcmd, 1) if elapsed_vcmd > 0 else 0
                st.caption(
                    f"⏱️ {elapsed_vcmd:.1f}s  •  🔥 {tok_s_vcmd} tok/s  •  "
                    f"🚗 Vehicle Command (SLM)"
                )

            if pretty_vcmd:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"```json\n{pretty_vcmd}\n```",
                    "meta": "Vehicle Command — SLM generated"
                })
            st.session_state.query_count += 1
            return

        # ── Step 2: Handle greetings / help / off-topic without LLM ──
        stripped = user_input.strip().lower()
        words = set(stripped.split())

        GREETINGS = {
            "hi", "hello", "hey", "hiya", "howdy",
            "good morning", "good afternoon",
            "good evening", "hi there", "hello there",
            "greetings", "sup", "yo", "hola",
            "hey there", "what's up", "wassup",
        }
        is_greeting = (
            stripped in GREETINGS
            or (len(words) <= 3 and words & {"hi", "hello", "hey", "hiya", "howdy"})
        )

        if is_greeting:
            hour = datetime.now().hour
            tod = (
                "Good morning" if hour < 12
                else "Good afternoon" if hour < 18
                else "Good evening"
            )
            greeting_resp = (
                f"{tod}! I'm **AutoDiag** — your AI automotive assistant.\n\n"
                f"Here's what I can help with:\n"
                f"- **Fault codes** — type a code like `P0301`\n"
                f"- **Sensor readings** — e.g. `coolant 108°C oil 14 PSI`\n"
                f"- **Symptoms** — e.g. `grinding noise when braking`\n"
                f"- **DLT / ECU logs** — upload or paste log data\n"
                f"- **Maintenance** — e.g. `when should I change oil?`\n"
                f"- **Safety** — e.g. `safe to drive with P0420?`\n"
                f"- **Cost estimates** — e.g. `how much to fix P0171?`\n"
                f"- **Vehicle control** — e.g. `open right window`, `lock all doors`, `turn on headlights`\n\n"
                f"Just type your question!"
            )
            with st.chat_message("assistant", avatar="\U0001f916"):
                st.markdown(greeting_resp)
            st.session_state.messages.append({
                "role": "assistant",
                "content": greeting_resp,
                "meta": "Greeting"
            })
            st.session_state.query_count += 1
            return

        if stripped in {"help", "?", "commands"}:
            help_resp = (
                "**AutoDiag — Quick Guide**\n\n"
                "| What to do | Example |\n"
                "|---|---|\n"
                "| Fault code | `P0301` or `P0171 P0300` |\n"
                "| Sensor data | `coolant 108°C battery 11.6V` |\n"
                "| Symptom | `engine knocking at idle` |\n"
                "| DLT log | Upload from sidebar or paste text |\n"
                "| Maintenance | `when to change oil?` |\n"
                "| Safety check | `safe to drive with P0300?` |\n"
                "| Cost estimate | `how much to fix P0420?` |\n"
                "| Vehicle control | `open right window` or `lock doors` |\n"
            )
            with st.chat_message("assistant", avatar="\U0001f916"):
                st.markdown(help_resp)
            st.session_state.messages.append({
                "role": "assistant",
                "content": help_resp,
                "meta": "Help"
            })
            st.session_state.query_count += 1
            return

        # ── Step 3: Fall back to LLM ──
        has_dtc = bool(re.search(r'\b[PBCU][0-9]{4}\b', user_input.upper()))

        # Build prompt
        if has_dtc:
            codes = re.findall(r'\b([PBCU][0-9]{4})\b', user_input.upper())
            codes_str = ", ".join(codes)
            if len(codes) == 1:
                prompt = (
                    f"Analyze OBD-II fault code: {codes[0]}\n\n"
                    f"Provide: meaning, top causes with probability %, "
                    f"severity (CRITICAL/HIGH/MEDIUM/LOW), safe to drive?, "
                    f"immediate action, estimated repair cost."
                )
            else:
                prompt = (
                    f"Multiple OBD-II fault codes: {codes_str}\n\n"
                    f"For each code: meaning and severity. "
                    f"Then: are they related? Which to fix first? "
                    f"Combined severity? Total repair cost? Safe to drive?"
                )
            max_tokens = 400
        elif st.session_state.dlt_content:
            prompt = build_chat_prompt(user_input, st.session_state.dlt_content)
            max_tokens = 350
        else:
            prompt = user_input
            max_tokens = 300

        # Stream response (multilingual)
        with st.chat_message("assistant", avatar="🤖"):
            placeholder = st.empty()
            full_response = ""

            start = time.time()
            for token in llm.multilingual_stream(prompt, lang=detected_lang, max_tokens=max_tokens):
                full_response += token
                placeholder.markdown(full_response + "▌")

            elapsed = time.time() - start
            tokens = len(full_response.split())
            tok_s = round(tokens / elapsed, 1) if elapsed > 0 else 0
            placeholder.markdown(full_response)
            lang_label = SUPPORTED_LANGUAGES.get(detected_lang, "English")
            st.caption(f"⏱️ {elapsed:.1f}s  •  🔥 {tok_s} tok/s  •  📦 {tokens} tokens  •  🌐 {lang_label}")
            render_tts_player(full_response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "meta": f"{elapsed:.1f}s • {tok_s} tok/s • {tokens} tokens • {lang_label}"
        })
        st.session_state.query_count += 1


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────

def main():
    init_session()
    model = render_sidebar()
    llm = get_llm(model)

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🚗 AutoDiag — Automotive Diagnostic AI</h1>
        <p>Upload DLT logs • Analyze fault codes • Chat with Phi-3.5 via Ollama • 🌐 Multilingual • 🎤 Voice Input</p>
    </div>
    """, unsafe_allow_html=True)

    # Show DLT viewer if file is loaded
    if st.session_state.dlt_parsed:
        render_dlt_viewer()
        st.markdown("---")

    # No file loaded — show instructions
    if not st.session_state.dlt_content and not st.session_state.messages:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            ### 📂 Upload DLT Log
            Upload a `.txt` DLT log file from the sidebar
            or pick a sample scenario to get started.
            """)
        with col2:
            st.markdown("""
            ### 💬 Chat Directly
            Type a DTC code like `P0301` or ask any
            car question in the chat below.
            Supports 12+ languages — just type in yours!
            """)
        with col3:
            st.markdown("""
            ### 🔍 What I Analyze
            - DLT ECU logs → DTC extraction
            - Fault codes → root cause
            - Sensor data → health check
            - Symptoms → diagnosis
            - 🌐 Multilingual  •  🎤 Voice
            """)
        st.markdown("---")

    # Chat interface
    render_chat(llm)


if __name__ == "__main__":
    main()
