"""
simulate_real.py
AutoDiag with REAL Phi-3.5 Mini via Ollama.
No mock responses - real AI analysis.

Run:
  python simulate_real.py
  python simulate_real.py --stream
"""

import re
import sys
import time
import json
import argparse
from datetime import datetime
from colorama import init, Fore, Style

init(autoreset=True)

from llm_real import OllamaEngine
from dataset.automotive_usecases import AUTOMOTIVE_USECASES
from engine.vehicle_command import VehicleCommandController, format_command_response

# Shared controller instance
_vcc = VehicleCommandController()


# ─────────────────────────────────────────────────
# PROMPT BUILDER
# Builds smart prompts for Phi-3.5 Mini
# ─────────────────────────────────────────────────

class PromptBuilder:
    """Builds optimized prompts for automotive queries"""

    @staticmethod
    def dtc(codes: list) -> str:
        codes_str = ", ".join(codes)

        if len(codes) == 1:
            return f"""Analyze OBD-II fault code: {codes[0]}

Provide: meaning, top causes with probability %, severity (CRITICAL/HIGH/MEDIUM/LOW), safe to drive?, immediate action, estimated repair cost."""

        else:
            return f"""Multiple OBD-II fault codes: {codes_str}

For each code: meaning and severity.
Then: are they related to one root cause? Which to fix first? Combined severity? Total repair cost? Safe to drive?"""

    @staticmethod
    def sensor(sensor_text: str) -> str:
        return f"""Analyze these vehicle sensor readings:

{sensor_text}

Provide structured diagnosis: overall status (CRITICAL/WARNING/NORMAL), which readings are abnormal and why, risk level, severity, recommended action, and estimated repair cost if needed."""

    @staticmethod
    def symptom(symptom_text: str) -> str:
        return f"""A driver describes this symptom: "{symptom_text}"

Explain what could be going on in simple terms. What are the most likely causes? Should they be worried? What should they do next?"""

    @staticmethod
    def maintenance(question: str) -> str:
        return f"""A car owner asks: "{question}"

Answer their question directly and clearly, like a friendly mechanic explaining to a customer. Do NOT include severity ratings or diagnostic codes unless they asked. Keep it practical."""

    @staticmethod
    def dlt(log_text: str) -> str:
        return f"""Analyze DLT ECU log messages:

{log_text}

Provide: what failure occurred, source ECU/system, failure sequence, severity, expected DTC codes, corrective action."""

    @staticmethod
    def safety(question: str) -> str:
        return f"""A driver asks: "{question}"

Give a clear yes or no answer first, then explain why in plain language. What should they do?"""

    @staticmethod
    def cost(question: str) -> str:
        return f"""A car owner asks about cost: "{question}"

Give a straightforward cost estimate and explain what affects the price. Keep it conversational."""

    @staticmethod
    def emergency(situation: str) -> str:
        return f"""URGENT situation: "{situation}"

Tell the driver exactly what to do right now, step by step. Be brief and direct — this is an emergency."""

    @staticmethod
    def general(question: str) -> str:
        return f"""A car owner asks: "{question}"

Answer their question directly and simply. Do NOT include any fault codes, diagnostic formats, severity ratings, or repair costs unless they specifically asked for that. Just have a normal helpful conversation."""


# ─────────────────────────────────────────────────
# INTENT CLASSIFIER
# Detects what type of query the user sent
# ─────────────────────────────────────────────────

class IntentClassifier:
    """Classifies user input to route to right prompt"""

    GREETINGS = {
        "hi", "hello", "hey", "hiya", "howdy",
        "good morning", "good afternoon",
        "good evening", "hi there", "hello there",
        "greetings", "sup", "yo", "hola",
        "hey there", "what's up", "wassup"
    }

    EXIT_WORDS = {
        "quit", "exit", "q", "bye", "goodbye",
        "close", "stop", "done", "finish", "end"
    }

    def classify(self, text: str) -> str:
        stripped = text.strip().lower()
        words    = set(stripped.split())

        # ── Exact matches first ───────────────────

        # Greeting — ONLY short greetings
        if stripped in self.GREETINGS:
            return "GREETING"
        if len(words) <= 3 and words & {
            "hi", "hello", "hey", "hiya", "howdy"
        }:
            return "GREETING"

        # Exit
        if stripped in self.EXIT_WORDS:
            return "EXIT"

        # Help
        if stripped in {"help", "?", "commands"}:
            return "HELP"

        # Stats
        if stripped in {"stats", "statistics",
                         "performance", "info"}:
            return "STATS"

        # ── Content detection ─────────────────────

        # DTC fault codes — highest priority
        if re.search(r'\b[PBCU][0-9]{4}\b', text.upper()):
            return "DTC"

        # Sensor readings
        if self._has_sensors(stripped):
            return "SENSOR"

        # DLT log data
        if self._is_dlt(stripped):
            return "DLT"

        # Emergency situations
        if self._is_emergency(stripped):
            return "EMERGENCY"

        # Maintenance questions
        if self._is_maintenance(stripped):
            return "MAINTENANCE"

        # Safety questions
        if self._is_safety(stripped):
            return "SAFETY"

        # Cost questions
        if self._is_cost(stripped):
            return "COST"

        # Noise / symptom descriptions
        if self._is_symptom(stripped):
            return "SYMPTOM"

        # General automotive — only if car-related
        if self._is_automotive(stripped):
            return "GENERAL"

        # Vehicle actuator command — must come before GENERAL
        if VehicleCommandController.is_vehicle_command(text):
            return "VEHICLE_CMD"

        # Not car-related at all
        return "OFF_TOPIC"

    def _is_automotive(self, text: str) -> bool:
        auto_words = [
            "car", "vehicle", "engine", "motor",
            "transmission", "brake", "tire", "tyre",
            "wheel", "battery", "alternator", "starter",
            "fuel", "gas", "petrol", "diesel",
            "exhaust", "catalytic", "oxygen sensor",
            "spark", "ignition", "coolant",
            "radiator", "thermostat", "head gasket",
            "timing belt", "timing chain",
            "serpentine", "drive belt",
            "power steering", "suspension",
            "shock", "strut", "cv joint",
            "axle", "differential", "clutch",
            "gearbox", "rpm", "horsepower", "torque",
            "obd", "dtc", "fault code", "scan tool",
            "mechanic", "garage", "dealership",
            "repair", "service", "maintenance",
            "dashboard", "warning light", "mil",
            "mileage", "odometer", "mpg",
            "airbag", "srs", "abs", "esc",
            "turbo", "supercharger", "intake",
            "manifold", "piston", "cylinder",
            "crankshaft", "camshaft", "valve",
            "oil", "filter", "wiper", "headlight",
            "taillight", "windshield", "radiator",
            "ac", "air conditioning", "heater",
            "steering", "alignment", "tow",
            "roadside", "breakdown", "drive",
            "driving", "highway", "idle",
            "acceleration", "deceleration",
            # Automotive engineering / embedded
            "arxml", "autosar", "can bus", "canbus",
            "lin bus", "flexray", "someip", "some/ip",
            "uds", "doip", "j1939", "dlt", "dbc",
            "ldf", "fibex", "odx", "pdx", "a2l",
            "ecu", "adas", "lidar", "radar", "v2x",
            "bootloader", "flashing", "ota", "firmware",
            "calibration", "diagnostic",
            "bms", "inverter", "ev", "hybrid",
        ]
        return any(kw in text for kw in auto_words)

    def _has_sensors(self, text: str) -> bool:
        unit_patterns = [
            r'\d+\s*°[cCfF]',
            r'\d+\.?\d*\s*[vV](?:\s|$)',
            r'\d+\s*psi',
            r'\d+\s*rpm',
            r'\d+\s*km/?h',
        ]
        sensor_keywords = [
            "coolant", "oil pressure", "battery voltage",
            "rpm", "fuel level", "engine temp",
            "battery is", "voltage is",
            "temperature is", "pressure is"
        ]
        has_unit = any(
            re.search(p, text, re.IGNORECASE)
            for p in unit_patterns
        )
        has_keyword = any(kw in text for kw in sensor_keywords)
        has_number  = bool(re.search(r'\d+', text))

        return has_unit or (has_keyword and has_number)

    def _is_dlt(self, text: str) -> bool:
        # Questions ABOUT DLT ("what is dlt", "explain dlt") are GENERAL, not DLT log analysis
        question_words = ["what is", "what's", "explain", "define", "tell me about", "describe"]
        if any(text.startswith(qw) or text.startswith(qw.replace(" ", " ")) for qw in question_words):
            return False
        dlt_keywords = [
            "dlt log", "dlt error", "dlt fatal",
            "dlt message", "ecu log", "heap overflow",
            "fatal error", "ecu error",
            "can log", "app_id",
            "context_id", "diagnostic log"
        ]
        return any(kw in text for kw in dlt_keywords)

    def _is_emergency(self, text: str) -> bool:
        emergency_words = [
            "smoking", "on fire", "fire", "flames",
            "smoke coming", "steam coming",
            "emergency", "broke down",
            "won't move", "stuck on road",
            "smoke from engine", "steam from",
            "engine seized", "no brakes"
        ]
        return any(kw in text for kw in emergency_words)

    def _is_maintenance(self, text: str) -> bool:
        maintenance_pairs = [
            ("oil",   ["change", "when", "how often",
                        "interval", "replace"]),
            ("tire",  ["rotation", "replace", "when",
                        "how often", "pressure"]),
            ("brake", ["when", "replace", "pad",
                        "fluid", "how often"]),
            ("spark", ["plug", "replace", "interval",
                        "when", "change"]),
            ("filter",["when", "replace", "change",
                        "how often", "air"]),
            ("coolant",["flush", "change", "when",
                         "interval", "replace"]),
        ]
        for base, related in maintenance_pairs:
            if base in text and any(
                r in text for r in related
            ):
                return True

        if any(phrase in text for phrase in [
            "how often", "when should i",
            "service interval", "maintenance schedule",
            "service due", "overdue"
        ]):
            return True

        return False

    def _is_safety(self, text: str) -> bool:
        safety_phrases = [
            "safe to drive", "can i drive",
            "should i drive", "is it ok to drive",
            "keep driving", "continue driving",
            "ok to drive", "drive with",
            "should i pull over",
            "pull over now", "stop driving"
        ]
        return any(ph in text for ph in safety_phrases)

    def _is_cost(self, text: str) -> bool:
        cost_words = [
            "how much", "cost", "price", "expensive",
            "repair cost", "estimate", "quote",
            "worth fixing", "affordable",
            "labor cost", "parts cost"
        ]
        return any(kw in text for kw in cost_words)

    def _is_symptom(self, text: str) -> bool:
        symptom_words = [
            "noise", "sound", "grinding", "squealing",
            "squeaking", "rattling", "rattle",
            "clicking", "knocking", "ticking",
            "rumbling", "humming", "vibration",
            "shaking", "wobbling", "pulling",
            "drifting", "stalling", "stalls",
            "hesitation", "jerking", "rough idle",
            "misfiring", "backfire", "sputtering",
            "overheating", "overheated", "leaking",
            "dripping", "hard to start",
            "won't start", "check engine",
            "warning light", "smell", "burning smell"
        ]
        return any(kw in text for kw in symptom_words)


# ─────────────────────────────────────────────────
# DISPLAY
# ─────────────────────────────────────────────────

class Display:
    """Terminal display with colors"""

    def banner(self, model: str):
        print(Fore.CYAN + Style.BRIGHT)
        print("╔" + "═"*55 + "╗")
        print(
            "║  🚗  AUTODIAG — REAL AI MODE" +
            " "*25 + "║"
        )
        print(
            f"║  🤖 Powered by: {model:<39}║"
        )
        print(
            f"║  📡 Via: Ollama (local, no internet)  "
            f"{'':>14}║"
        )
        print("╚" + "═"*55 + "╝")
        print(Style.RESET_ALL)

    def prompt(self):
        print(
            Fore.GREEN + Style.BRIGHT +
            "\nYou ➤  " +
            Style.RESET_ALL,
            end=""
        )

    def thinking(self, model: str):
        print(
            Fore.YELLOW +
            f"\n🤖 {model} analyzing..." +
            Style.RESET_ALL
        )

    def response_normal(self, result: dict):
        """Display complete response"""
        text     = result.get("text", "")
        time_s   = result.get("time_s", 0)
        tokens   = result.get("tokens", 0)
        tok_s    = result.get("tok_per_sec", 0)
        model    = result.get("model", "")
        success  = result.get("success", False)

        if not success:
            print(
                Fore.RED + Style.BRIGHT +
                f"\n❌ {text}" +
                Style.RESET_ALL
            )
            print(
                Fore.YELLOW +
                "   Make sure: ollama serve is running" +
                Style.RESET_ALL
            )
            return

        print()
        print(Fore.CYAN + Style.BRIGHT +
              "╔" + "═"*55 + "╗")
        print(f"║  🤖 AutoDiag  [{model}]")
        print("╠" + "═"*55 + "╣")
        print(Style.RESET_ALL)

        # Print response with indentation
        for line in text.split("\n"):
            print(Fore.WHITE + "  " + line)

        print()
        print(Fore.CYAN + Style.BRIGHT +
              "╠" + "═"*55 + "╣")
        print(
            Fore.YELLOW +
            f"  ⏱️  {time_s}s  │  "
            f"🔥 {tok_s} tok/s  │  "
            f"📦 {tokens} tokens"
        )
        print(
            Fore.CYAN + Style.BRIGHT +
            "╚" + "═"*55 + "╝"
        )
        print(Style.RESET_ALL)

    def response_stream_start(self, model: str):
        """Start streaming display"""
        print()
        print(Fore.CYAN + Style.BRIGHT +
              "╔" + "═"*55 + "╗")
        print(f"║  🤖 AutoDiag  [{model}]  ← streaming")
        print("╠" + "═"*55 + "╣")
        print(Style.RESET_ALL + Fore.WHITE +
              "  ", end="", flush=True)

    def response_stream_end(self,
                             time_s: float,
                             tokens: int,
                             tok_s: float):
        """End streaming display"""
        print()
        print(Fore.CYAN + Style.BRIGHT +
              "╠" + "═"*55 + "╣")
        print(
            Fore.YELLOW +
            f"  ⏱️  {time_s}s  │  "
            f"🔥 {tok_s} tok/s  │  "
            f"📦 {tokens} tokens"
        )
        print(
            Fore.CYAN + Style.BRIGHT +
            "╚" + "═"*55 + "╝"
        )
        print(Style.RESET_ALL)

    def print_stats(self, stats: dict):
        print(Fore.CYAN + Style.BRIGHT +
              "\n📊 SESSION STATS")
        print("─" * 45)
        for k, v in stats.items():
            if k not in ["start_dt"]:
                label = k.replace("_", " ").title()
                print(
                    Fore.WHITE +
                    f"  {label:<28}: {v}"
                )
        print(Style.RESET_ALL)

    def ecu_simulation(self, result, elapsed_ms: float = 0):
        """Render full ECU pipeline simulation for a vehicle command"""
        from engine.vehicle_command import VehicleCommandResult

        can   = result.can_frame
        jp    = result.json_payload
        ctype = result.command_type.upper()

        # ECU / system name map
        ECU_NAMES = {
            "window":  "BCM  (Body Control Module)   0x7B0",
            "door":    "BCM  (Body Control Module)   0x7B0",
            "mirror":  "BCM  (Body Control Module)   0x7B0",
            "light":   "LCM  (Lighting Control Mod.) 0x7C0",
            "sunroof": "SCM  (Sunroof Control Mod.)  0x7D0",
            "trunk":   "BCM  (Body Control Module)   0x7B0",
            "climate": "HVAC (Climate Control Mod.)  0x7E0",
        }
        ecu_label = ECU_NAMES.get(result.command_type, "BCM  0x7B0")

        print(Fore.CYAN + Style.BRIGHT)
        print("╔" + "═"*63 + "╗")
        print("║  🎙️  ECU SIMULATION  —  Vehicle Command Pipeline" + " "*13 + "║")
        print("╠" + "═"*63 + "╣")
        print(Style.RESET_ALL)

        # Step 1 – Voice → NL parse
        print(Fore.YELLOW + Style.BRIGHT + "  STEP 1 │ Voice / NL Command Received" + Style.RESET_ALL)
        print(Fore.WHITE  + f"          → Intent : {ctype} CONTROL" + Style.RESET_ALL)
        print(Fore.WHITE  + f"          → Target : {result.description}" + Style.RESET_ALL)
        print()

        # Step 2 – Target ECU
        print(Fore.YELLOW + Style.BRIGHT + "  STEP 2 │ Target ECU Resolved" + Style.RESET_ALL)
        print(Fore.WHITE  + f"          → ECU    : {ecu_label}" + Style.RESET_ALL)
        print(Fore.WHITE  + f"          → Bus    : CAN (High-Speed, 500 kbit/s)" + Style.RESET_ALL)
        print()

        # Step 3 – CAN frame
        print(Fore.YELLOW + Style.BRIGHT + "  STEP 3 │ CAN Bus Frame (ECU-Level)" + Style.RESET_ALL)
        print(Fore.GREEN)
        print(f"    ┌─────────────────────────────────────────────")
        print(f"    │  Interface : {can.interface}")
        print(f"    │  CAN ID    : {can.can_id_hex}   ({result.command_type.title()} Control)")
        print(f"    │  DLC       : {can.dlc}")
        print(f"    │  Data      : [{can.data_hex}]")
        if result.command_type == "window":
            d = can.data
            print(f"    │  Byte[0]   : 0x{d[0]:02X}  → Target window")
            print(f"    │  Byte[1]   : 0x{d[1]:02X}  → Action")
            print(f"    │  Byte[2]   : 0x{d[2]:02X}  → Position ({d[2]}%)")
            print(f"    │  Byte[3]   : 0x{d[3]:02X}  → Speed")
            print(f"    │  Byte[4-7] : 00 00 00 00  → Reserved")
        print(f"    │  Timestamp : {can.timestamp}")
        print(f"    └─────────────────────────────────────────────")
        print(Style.RESET_ALL)

        # Step 4 – JSON payload
        print(Fore.YELLOW + Style.BRIGHT + "  STEP 4 │ JSON Command Payload (Application-Level)" + Style.RESET_ALL)
        print(Fore.WHITE)
        for line in json.dumps(jp, indent=4).splitlines():
            print("    " + line)
        print(Style.RESET_ALL)

        # Step 5 – ECU ACK
        print(Fore.YELLOW + Style.BRIGHT + "  STEP 5 │ ECU Acknowledgement" + Style.RESET_ALL)
        print(Fore.GREEN  + Style.BRIGHT + "    ✅  ACK received — command executed successfully" + Style.RESET_ALL)
        if elapsed_ms:
            print(Fore.WHITE + f"    ⏱️   Round-trip latency : {elapsed_ms:.1f} ms" + Style.RESET_ALL)
        print()

        print(Fore.CYAN + Style.BRIGHT + "╠" + "═"*63 + "╣")
        print(Fore.YELLOW + "  💡 " + result.recommended_format.split('\n')[0])
        print(Fore.CYAN + Style.BRIGHT + "╚" + "═"*63 + "╝" + Style.RESET_ALL)
        print()

    def print_tip(self, intent: str):
        """Show follow-up tip based on intent"""
        tips = {
            "DTC":       "💡 Try: 'is it safe to drive?' or 'how much to fix?'",
            "SENSOR":    "💡 Add more sensors for full analysis",
            "EMERGENCY": "⛔ Type: emergency for full safety guide",
            "SYMPTOM":   "💡 Got a fault code? Type it for deeper analysis",
        }
        tip = tips.get(intent)
        if tip:
            print(Fore.YELLOW + f"  {tip}" + Style.RESET_ALL)


# ─────────────────────────────────────────────────
# STATIC RESPONSES (No LLM needed for these)
# ─────────────────────────────────────────────────

def get_greeting(model: str) -> str:
    hour = datetime.now().hour
    tod  = (
        "Good morning"    if hour < 12
        else "Good afternoon" if hour < 18
        else "Good evening"
    )
    return f"""{tod}! 👋 I'm AutoDiag.

Powered by {model} — Im your AI Assitant for Automotive. how can i help you.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT CAN I HELP WITH?
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  🔴 Fault code?         → Type: P0301
  📊 Sensor readings?    → Type: coolant 108°C oil 14 PSI
  🔊 Strange noise?      → Type: grinding noise when braking
  🔧 Maintenance?        → Type: when should I change oil?
  🛡️  Safe to drive?     → Type: safe to drive with P0420?
  📂 DLT log?            → Type: DLT FATAL heap overflow
  ❓ Any car question?   → Just type it naturally!

Type 'help' for full command list."""


def get_help() -> str:
    return """AUTODIAG — HELP GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📌 FAULT CODE ANALYSIS
   → P0301
   → C0031
   → U0100
   → P0171 P0300 P0420   (multiple codes)

📌 SENSOR READING ANALYSIS
   → coolant 108°C
   → coolant 108°C oil pressure 14 PSI RPM 3200
   → battery voltage 11.6V
   → fuel level 8%

📌 SYMPTOM / NOISE DIAGNOSIS
   → grinding noise when braking
   → engine knocking at idle
   → car stalls at traffic lights
   → rough idle and vibration
   → check engine light flashing

📌 DLT LOG ANALYSIS
   → DLT shows FATAL heap overflow ECU1 ENGI
   → ECU log: ERROR fuel pressure 280kPa

📌 MAINTENANCE QUESTIONS
   → when should I change my oil?
   → how often should I rotate tires?
   → spark plug replacement interval

📌 SAFETY DECISIONS
   → is it safe to drive with P0300?
   → should I pull over now?

📌 COST ESTIMATES
   → how much to fix P0420?
   → brake pad replacement cost

📌 EMERGENCIES
   → my car is smoking
   → engine overheating now

📌 COMMANDS
   → help    This guide
   → stats   Session statistics
   → quit    Exit

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Real AI — ask anything about your vehicle!"""


# ─────────────────────────────────────────────────
# MAIN APPLICATION
# ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AutoDiag with Phi-3.5 Mini"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="phi3.5",
        help="Ollama model (default: phi3.5)"
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        default=True,
        help="Stream response token by token (default: on)"
    )
    parser.add_argument(
        "--no-stream",
        action="store_false",
        dest="stream",
        help="Wait for full response before display"
    )
    args = parser.parse_args()

    # ── Initialize ────────────────────────────────
    display    = Display()
    classifier = IntentClassifier()
    builder    = PromptBuilder()

    display.banner(args.model)
    print(Fore.YELLOW + "Connecting to Ollama..." +
          Style.RESET_ALL)

    llm = OllamaEngine(model=args.model)

    # Session stats
    session = {
        "model":           args.model,
        "mode":            "streaming" if args.stream
                           else "standard",
        "start_time":      datetime.now().strftime("%H:%M:%S"),
        "start_dt":        datetime.now(),
        "total_queries":   0,
        "dtc_analyses":    0,
        "sensor_analyses": 0,
        "symptom_queries": 0,
    }

    print(
        Fore.GREEN + Style.BRIGHT +
        "\n✅ AutoDiag ready! Ask anything.\n" +
        Style.RESET_ALL
    )

    # ── MAIN LOOP ─────────────────────────────────
    while True:
        try:
            display.prompt()
            user_input = input().strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if not user_input:
            continue

        # ── Classify intent ───────────────────────
        intent = classifier.classify(user_input)

        # ── Non-LLM commands ──────────────────────

        if intent == "EXIT":
            elapsed = datetime.now() - session["start_dt"]
            session["session_duration"] = \
                str(elapsed).split(".")[0]
            session.update(llm.stats())
            display.print_stats(session)
            print(
                Fore.CYAN + Style.BRIGHT +
                "\n👋 Goodbye! Drive safely! 🚗\n" +
                Style.RESET_ALL
            )
            break

        if intent == "GREETING":
            print(
                Fore.CYAN +
                "\n" + get_greeting(llm.model) +
                Style.RESET_ALL
            )
            continue

        if intent == "HELP":
            print(
                Fore.CYAN +
                "\n" + get_help() +
                Style.RESET_ALL
            )
            continue

        if intent == "STATS":
            elapsed = datetime.now() - session["start_dt"]
            session["session_duration"] = \
                str(elapsed).split(".")[0]
            session.update(llm.stats())
            display.print_stats(session)
            continue

        # ── Build prompt based on intent ──────────

        # ── Knowledge base lookup (exact match only, no LLM) ──
        from dataset.automotive_usecases import AUTOMOTIVE_USECASES
        kb_answer = None
        user_lower = user_input.lower().strip()
        for entry in AUTOMOTIVE_USECASES:
            if user_lower == entry["input"].lower().strip():
                kb_answer = entry["output"]
                break

        if kb_answer:
            print()
            print(Fore.CYAN + Style.BRIGHT +
                  "\u2554" + "\u2550"*55 + "\u2557")
            print(f"\u2551  \U0001f916 AutoDiag  [Knowledge Base]")
            print("\u2560" + "\u2550"*55 + "\u2563")
            print(Style.RESET_ALL)
            for line in kb_answer.split("\n"):
                print(Fore.WHITE + "  " + line)
            print()
            print(Fore.CYAN + Style.BRIGHT +
                  "\u2560" + "\u2550"*55 + "\u2563")
            print(
                Fore.YELLOW +
                "  \u26a1 Instant answer from knowledge base"
            )
            print(
                Fore.CYAN + Style.BRIGHT +
                "\u255a" + "\u2550"*55 + "\u255d"
            )
            print(Style.RESET_ALL)
            session["total_queries"] += 1
            continue

        # ── VEHICLE COMMAND — ECU simulation ──────────────
        if intent == "VEHICLE_CMD":
            t0        = time.time()
            cmd_result = _vcc.parse_and_build(user_input)
            elapsed_ms = (time.time() - t0) * 1000 + 12  # +12 ms simulated bus latency
            if cmd_result:
                session["total_queries"] += 1
                display.ecu_simulation(cmd_result, elapsed_ms)
            else:
                print(
                    Fore.YELLOW +
                    "\n⚠️  Could not parse the vehicle command.\n"
                    "   Try: 'lower the right window' or 'lock all doors'" +
                    Style.RESET_ALL
                )
            continue

        display.thinking(llm.model)

        # Token limits per intent — shorter for
        # simple queries, longer for multi-code DTC
        TOKEN_LIMITS = {
            "DTC":         400,
            "SENSOR":      350,
            "DLT":         400,
            "EMERGENCY":   250,
            "MAINTENANCE": 300,
            "SAFETY":      200,
            "COST":        300,
            "SYMPTOM":     350,
            "GENERAL":     300,
        }

        if intent == "DTC":
            codes  = re.findall(
                r'\b([PBCU][0-9]{4})\b',
                user_input.upper()
            )
            prompt = builder.dtc(codes)
            if len(codes) > 1:
                TOKEN_LIMITS["DTC"] = 500
            session["dtc_analyses"] += 1

        elif intent == "SENSOR":
            prompt = builder.sensor(user_input)
            session["sensor_analyses"] += 1

        elif intent == "DLT":
            prompt = builder.dlt(user_input)

        elif intent == "EMERGENCY":
            prompt = builder.emergency(user_input)

        elif intent == "MAINTENANCE":
            prompt = builder.maintenance(user_input)

        elif intent == "SAFETY":
            prompt = builder.safety(user_input)

        elif intent == "COST":
            prompt = builder.cost(user_input)

        elif intent == "SYMPTOM":
            prompt = builder.symptom(user_input)
            session["symptom_queries"] += 1

        else:
            prompt = builder.general(user_input)

        max_tokens = TOKEN_LIMITS.get(intent, 300)
        session["total_queries"] += 1

        # ── STREAMING MODE ────────────────────────
        if args.stream:
            display.response_stream_start(llm.model)
            start     = time.time()
            full_text = ""

            try:
                for token in llm.stream(prompt, max_tokens=max_tokens):
                    # Indent after newlines to align with box
                    display_token = token.replace("\n", "\n  ")
                    print(
                        Fore.WHITE + display_token,
                        end="",
                        flush=True
                    )
                    full_text += token
            except KeyboardInterrupt:
                print(
                    Fore.YELLOW +
                    "\n\n⚠️  Response interrupted." +
                    Style.RESET_ALL
                )

            elapsed   = time.time() - start
            tokens    = len(full_text.split())
            tok_per_s = round(
                tokens / elapsed if elapsed else 0, 1
            )
            display.response_stream_end(
                round(elapsed, 2),
                tokens,
                tok_per_s
            )

        # ── STANDARD MODE ─────────────────────────
        else:
            try:
                result = llm.chat(prompt, max_tokens=max_tokens)
            except KeyboardInterrupt:
                print(
                    Fore.YELLOW +
                    "\n\n⚠️  Response interrupted." +
                    Style.RESET_ALL
                )
                continue
            display.response_normal(result)
            display.print_tip(intent)


# ─────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────

if __name__ == "__main__":
    main()
