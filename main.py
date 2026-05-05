"""
main.py
Automotive Diagnostic & DLT Analysis System
Jetson AGX Orin 64GB + Mistral 7B
"""

import os
import sys
import time
import json
import logging
import threading
from datetime import datetime
from collections import deque
from typing import Optional, List, Dict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("./logs/system.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

from config import cfg
from ingestion.obd_reader import OBDReader, VehicleData
from ingestion.can_reader import CANReader
from ingestion.dlt_parser import DLTLiveReader, DLTTextParser
from engine.rule_engine import RuleEngine
from engine.llm_engine import LLMEngine
from engine.context_builder import ContextBuilder
from analysis.dtc_analyzer import DTCAnalyzer
from analysis.dlt_analyzer import DLTAnalyzer
from analysis.pattern_detector import PatternDetector
from analysis.dlt_windowing import (
    summarize_window,
    detect_window_anomalies,
)
from interface.dashboard import Dashboard


class AutomotiveDiagnosticSystem:
    """
    Complete automotive AI system.
    Integrates OBD-II, CAN Bus, DLT, and LLM.
    """

    def __init__(self):
        self._print_banner()
        os.makedirs("./logs", exist_ok=True)

        # Initialize components
        logger.info("Initializing system components...")

        self.obd         = OBDReader()
        self.can         = CANReader()
        self.rules       = RuleEngine()
        self.llm         = LLMEngine()
        self.ctx_builder = ContextBuilder()
        self.dtc_anal    = DTCAnalyzer(self.llm)
        self.dlt_anal    = DLTAnalyzer(self.llm)
        self.patterns    = PatternDetector()
        self.dashboard   = Dashboard()
        self.dlt_live    = DLTLiveReader()

        # State
        self.monitoring   = False
        self.session_start = datetime.now()
        self.sensor_history = deque(maxlen=50)
        self.alert_count    = 0

        # DLT middleware state
        self._last_event_ts = {}
        self._window_buffer = []
        self._window_open_ts = None
        self._metrics = {
            "alerts_total": 0,
            "latency_ms": [],
            "category_counts": {
                "sequence": 0,
                "frequency": 0,
                "timing": 0,
                "content": 0,
                "absence": 0
            }
        }

        logger.info("System initialized!")

    def _print_banner(self):
        print("\n" + "═" * 58)
        print("  🚗 AUTOMOTIVE DIAGNOSTIC & DLT ANALYSIS AI")
        print(f"  Platform : Jetson AGX Orin 64GB")
        print(f"  Model    : {cfg.MODEL_NAME[:40]}")
        print(f"  Version  : 1.0.0")
        print(f"  Time     : "
              f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("═" * 58)

    # ── STARTUP ───────────────────────────────────

    def start(self):
        """Start the complete system"""

        # Connect interfaces
        self.obd.connect()
        self.can.setup_interface()

        # Try DLT live connection
        dlt_ok = self.dlt_live.connect()
        if dlt_ok:
            self.dlt_live.start_reading(
                callback=self._on_live_dlt,
                filter_levels=["FATAL", "ERROR", "WARN", "INFO"]
            )
            logger.info("DLT live reader active")

        # Start background monitoring
        self.monitoring = True
        monitor_thread  = threading.Thread(
            target=self._monitor_loop,
            daemon=True
        )
        monitor_thread.start()

        print("\n✅ System Ready!")
        self.dashboard.print_commands()

        # Interactive loop
        self._interactive_loop()

    # ── MONITORING ────────────────────────────────

    def _monitor_loop(self):
        """Background monitoring thread"""
        last_alert = 0
        alert_cooldown = 30

        while self.monitoring:
            try:
                # Read sensors
                vehicle_data = self.obd.read_sensors()
                sensors      = vehicle_data.to_dict()

                # Update history
                self.sensor_history.append(sensors)
                self.ctx_builder.add_sensor_reading(sensors)
                self.patterns.add_reading(sensors)

                # Rule checks
                sensor_alerts  = self.rules.check_sensors(sensors)
                dtc_alerts     = self.rules.check_dtcs(
                    vehicle_data.active_dtcs
                )
                pattern_alerts = self.patterns.detect_all()
                all_alerts = sensor_alerts[:] + pattern_alerts

                if all_alerts:
                    worst = self.rules.get_worst_level(
                        all_alerts
                    )

                    current = time.time()
                    if (worst in ["CRITICAL", "HIGH"] and
                            current - last_alert > alert_cooldown):
                        last_alert = current
                        self.alert_count += 1
                        self._handle_alert(
                            all_alerts, vehicle_data
                        )

                time.sleep(cfg.OBD_POLL_SEC)

            except Exception as e:
                logger.error(f"Monitor error: {e}")
                time.sleep(5)

    def _handle_alert(self, alerts, vehicle_data):
        """Handle a detected alert"""
        normalized = []
        for alert in alerts:
            if hasattr(alert, "level"):
                normalized.append({
                    "level": alert.level,
                    "message": getattr(alert, "message", str(alert))
                })
            elif isinstance(alert, dict):
                normalized.append({
                    "level": alert.get("severity", alert.get("level", "LOW")),
                    "message": alert.get("description", str(alert))
                })
            else:
                normalized.append({
                    "level": "LOW",
                    "message": str(alert)
                })

        worst_alert = max(
            normalized,
            key=lambda a: {
                "CRITICAL": 4,
                "HIGH":     3,
                "WARNING":  2,
                "MEDIUM":   1,
                "LOW":      0
            }.get(a.get("level", "LOW"), 0)
        )

        msg = worst_alert.get("message", "")
        level = worst_alert.get("level", "WARNING")

        print(f"\n🚨 AUTO-ALERT [{level}]: {msg}")

        # LLM explanation
        context = self.ctx_builder.build_sensor_context(
            vehicle_data.to_dict()
        )
        result = self.llm.infer(
            f"Alert: {msg}. What must driver do immediately?",
            context,
            max_tokens=200
        )

        self.dashboard.print_alert(
            level, msg, result.get("text", "")
        )

    def _on_live_dlt(self, msg):
        """Callback for live DLT messages"""
        if not self._middleware_accept(msg):
            return

        self._middleware_enrich(msg)
        self._middleware_window_add(msg)

        logger.warning(
            f"DLT [{msg.log_level}] {msg.app_id}/{msg.context_id}: "
            f"{msg.payload[:80]}"
        )

        if msg.dtcs:
            self.patterns.add_dtcs(msg.dtcs)
            print(f"\n📡 DLT FAULT: {msg.dtcs}")

        window = self._middleware_window_flush_if_due()
        if window:
            anomalies = self._detect_window_anomalies(window)
            if anomalies:
                analysis = self.dlt_anal.analyze_window({
                    **window,
                    "anomalies": anomalies
                })
                self._emit_dlt_alerts(analysis)

    def _middleware_accept(self, msg) -> bool:
        if msg.log_level in cfg.DLT_PRIORITY_LEVELS:
            return True
        if not cfg.DLT_INCLUDE_INFO_SAMPLE:
            return False
        import random
        return random.random() < cfg.DLT_INFO_SAMPLE_RATE

    def _middleware_enrich(self, msg):
        now_ms = time.time() * 1000.0
        prev_ms = self._last_event_ts.get(msg.event_key)
        msg.delta_ms_prev_same_key = (
            0.0 if prev_ms is None else now_ms - prev_ms
        )
        self._last_event_ts[msg.event_key] = now_ms

    def _middleware_window_add(self, msg):
        if self._window_open_ts is None:
            self._window_open_ts = time.time()
        self._window_buffer.append(msg)
        if len(self._window_buffer) > cfg.DLT_MAX_MSG_PER_WINDOW:
            self._window_buffer.pop(0)

    def _middleware_window_flush_if_due(self) -> Optional[Dict]:
        if self._window_open_ts is None:
            return None

        elapsed_ms = (time.time() - self._window_open_ts) * 1000.0
        if elapsed_ms < cfg.DLT_WINDOW_MS:
            return None

        messages = self._window_buffer
        start_ts = self._window_open_ts
        self._window_buffer = []
        self._window_open_ts = time.time()

        if not messages:
            return None

        return self._build_window_summary(messages, start_ts)

    def _build_window_summary(self,
                              messages,
                              start_ts: float) -> Dict:
        summary = summarize_window(
            messages,
            index=0,
            baseline_context=self._estimate_drive_context(),
        )
        # Preserve wall-clock start/end from middleware open/flush times.
        end_ts = time.time()
        summary["window_start"] = datetime.fromtimestamp(start_ts).isoformat()
        summary["window_end"] = datetime.fromtimestamp(end_ts).isoformat()
        summary["detection_latency_ms"] = (end_ts - start_ts) * 1000.0
        return summary

    def _estimate_drive_context(self) -> str:
        if not self.sensor_history:
            return "unknown"

        latest = self.sensor_history[-1]
        speed = latest.get("speed_kmh", 0)
        rpm = latest.get("rpm", 0)

        if speed < 5 and rpm > 600:
            return "engine_start"
        if speed > 80:
            return "highway"
        if 5 <= speed <= 60:
            return "urban"
        return "parking"

    def _detect_window_anomalies(self, window: Dict) -> List[Dict]:
        return detect_window_anomalies(window, cfg.DLT_WINDOW_MS)

    def _emit_dlt_alerts(self, analysis: Dict):
        anomalies = analysis.get("anomalies", [])
        for anom in anomalies:
            category = anom.get("category", "content")
            if category in self._metrics["category_counts"]:
                self._metrics["category_counts"][category] += 1

        self._metrics["alerts_total"] += len(anomalies)
        self._metrics["latency_ms"].append(
            analysis.get("detection_latency_ms", 0.0)
        )

        print("\n📡 DLT ANOMALY ALERT")
        print(f"   Severity: {analysis.get('severity')}")
        print(f"   Context : {analysis.get('baseline_context')}")
        print(f"   Details : {analysis.get('analysis', '')[:220]}")

    # ── INTERACTIVE ───────────────────────────────

    def _interactive_loop(self):
        """Main user interaction loop"""
        while True:
            try:
                user_input = input("\nYou: ").strip()
            except KeyboardInterrupt:
                self._shutdown()
                break

            if not user_input:
                continue

            parts = user_input.lower().split()
            cmd   = parts[0] if parts else ""

            if cmd == "quit":
                self._shutdown()
                break

            elif cmd == "status":
                self._cmd_status()

            elif cmd == "dtc" and len(parts) > 1:
                code = parts[1].upper()
                self._cmd_dtc(code)

            elif cmd == "multi" and len(parts) > 1:
                codes = [p.upper() for p in parts[1:]]
                self._cmd_multi_dtc(codes)

            elif cmd == "analyze" and len(parts) > 1:
                self._cmd_analyze_dlt(parts[1])

            elif cmd == "perf":
                self._cmd_perf()

            elif cmd == "benchmark":
                self._cmd_benchmark()

            elif cmd == "help":
                self.dashboard.print_commands()

            else:
                self._cmd_chat(user_input)

    # ── COMMANDS ──────────────────────────────────

    def _cmd_chat(self, message: str):
        """Free-form chat with vehicle context"""
        print("AutoDiag: Analyzing...", end="\r")

        vehicle_data = self.obd.read_sensors()
        context      = self.ctx_builder.build_sensor_context(
            vehicle_data.to_dict()
        )
        result = self.llm.infer(message, context)

        self.dashboard.print_response(
            result.get("text", "No response"),
            result.get("time", 0),
            result.get("tok_per_sec", 0)
        )

    def _cmd_dtc(self, code: str):
        """Analyze a DTC code"""
        print(f"\n🔍 Analyzing {code}...")
        result = self.dtc_anal.analyze(code)

        print(f"\n{'─'*45}")
        print(f"📋 DTC ANALYSIS: {code}")
        print(f"{'─'*45}")

        if result.get("name"):
            print(f"Name     : {result['name']}")
        print(f"System   : {result.get('system', '?')}")
        print(f"Severity : {result['severity']}")
        print(f"Drive OK : "
              f"{'Yes' if result.get('safe_to_drive') else 'No'}")
        print(f"Cost     : {result.get('cost_range', '?')}")

        if result.get("llm_analysis"):
            print(f"\nAnalysis:")
            print(f"  {result['llm_analysis']}")
            print(f"\n[⏱️  {result.get('analysis_time_s', 0)}s | "
                  f"🔥 {result.get('tok_per_sec', 0)} tok/s]")

    def _cmd_multi_dtc(self, codes: List[str]):
        """Analyze multiple DTCs"""
        print(f"\n🔍 Multi-DTC Analysis: {', '.join(codes)}")
        result = self.dtc_anal.analyze_multiple(codes)

        print(f"\n{'─'*45}")
        print(f"📋 MULTI-DTC ANALYSIS")
        print(f"{'─'*45}")
        print(f"Codes    : {', '.join(codes)}")
        print(f"Worst    : {result['worst_severity']}")

        if result.get("correlation_analysis"):
            print(f"\nCorrelation Analysis:")
            print(f"  {result['correlation_analysis']}")

    def _cmd_analyze_dlt(self, file_path: str):
        """Analyze DLT log file"""
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return
        self.dlt_anal.analyze_file(
            file_path, deep_analysis=True
        )

    def _cmd_status(self):
        """Show vehicle status"""
        vehicle_data = self.obd.read_sensors()
        sensors      = vehicle_data.to_dict()
        self.dashboard.print_sensor_panel(sensors)

        uptime = int(
            (datetime.now() - self.session_start).seconds / 60
        )
        print(f"\n  Session: {uptime} min | "
              f"Alerts: {self.alert_count}")

    def _cmd_perf(self):
        """Show performance stats"""
        stats = self.llm.get_stats()
        self.dashboard.print_llm_stats(stats)

    def _cmd_benchmark(self):
        """Quick model benchmark"""
        print("\n⚡ QUICK BENCHMARK")
        print("─" * 40)

        tests = [
            "What does P0301 mean?",
            "Analyze: coolant_temp: 108°C, oil_pressure: 18 PSI",
            "Is it safe to drive with check engine light on?"
        ]

        for test in tests:
            start  = time.time()
            result = self.llm.infer(test, max_tokens=150)
            elapsed = time.time() - start

            print(f"\nQ: {test[:50]}")
            print(f"A: {result.get('text','')[:100]}...")
            print(f"   [{elapsed:.2f}s | "
                  f"{result.get('tok_per_sec',0)} tok/s]")

    # ── SHUTDOWN ──────────────────────────────────

    def _shutdown(self):
        """Clean shutdown"""
        print("\n\n👋 Shutting down AutoDiag...")
        self.monitoring = False
        self._flush_dlt_metrics()
        self.dlt_live.stop()
        self.can.stop()
        self.obd.disconnect()
        stats = self.llm.get_stats()
        print(f"Session: {stats['total_calls']} LLM calls | "
              f"{stats['total_tokens']} tokens")
        print("Goodbye!")

    def _flush_dlt_metrics(self):
        if not cfg.ENABLE_DLT_METRICS:
            return
        try:
            payload = {
                "timestamp": datetime.now().isoformat(),
                "alerts_total": self._metrics["alerts_total"],
                "category_counts": self._metrics["category_counts"],
                "avg_latency_ms": (
                    sum(self._metrics["latency_ms"]) /
                    max(1, len(self._metrics["latency_ms"]))
                )
            }
            with open(cfg.METRICS_OUT_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as exc:
            logger.warning(f"Could not write DLT metrics: {exc}")


# ─────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────

def main():
    system = AutomotiveDiagnosticSystem()
    system.start()


if __name__ == "__main__":
    main()
