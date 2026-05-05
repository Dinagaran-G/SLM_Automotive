"""
interface/dashboard.py
Terminal dashboard for automotive diagnostics
"""

import os
import time
import threading
import logging
from datetime import datetime
from typing import Optional
from collections import deque

logger = logging.getLogger(__name__)


class Dashboard:
    """
    Real-time terminal dashboard.
    Displays sensor data, alerts, and LLM responses.
    """

    def __init__(self):
        self.alerts       = deque(maxlen=10)
        self.last_sensors = {}
        self.llm_stats    = {}
        self._lock        = threading.Lock()

    def clear(self):
        os.system("clear" if os.name == "posix" else "cls")

    def print_header(self):
        print("═" * 58)
        print("  🚗 AUTOMOTIVE DIAGNOSTIC AI")
        print(f"  Platform : Jetson AGX Orin 64GB")
        print(f"  Time     : "
              f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("═" * 58)

    def print_sensor_panel(self, sensors: dict):
        """Print sensor status panel"""
        print("\n📊 VEHICLE SENSORS")
        print("─" * 40)

        sensor_display = [
            ("RPM",     "rpm",             "",     650,  6000),
            ("Speed",   "speed_kmh",       "km/h", 0,    200),
            ("Coolant", "coolant_temp",    "°C",   85,   100),
            ("Oil PSI", "oil_pressure",    "PSI",  25,   65),
            ("Battery", "battery_voltage", "V",    12.5, 14.8),
            ("Fuel",    "fuel_level_pct",  "%",    15,   100),
            ("Load",    "engine_load",     "%",    0,    100),
        ]

        for label, key, unit, low_ok, high_ok in sensor_display:
            value = sensors.get(key)
            if value is None:
                continue

            if value < low_ok or value > high_ok:
                status = "⚠️ "
            else:
                status = "✅"

            print(f"  {status} {label:<12}: "
                  f"{value:>8.1f} {unit}")

        dtcs = sensors.get("active_dtcs", [])
        if dtcs:
            print(f"\n  🔴 Active DTCs: {', '.join(dtcs)}")
        else:
            print(f"\n  ✅ No Active DTCs")

        alert = sensors.get("alert_level", "NORMAL")
        icons = {
            "CRITICAL": "⛔",
            "WARNING":  "⚠️ ",
            "FAULT":    "🔴",
            "NORMAL":   "✅"
        }
        print(f"\n  {icons.get(alert,'ℹ️ ')} Status: {alert}")

    def print_alert(self, level: str, message: str,
                     response: str = ""):
        """Print an alert with LLM response"""
        icons = {
            "CRITICAL": "⛔",
            "HIGH":     "🔴",
            "WARNING":  "⚠️ ",
            "MEDIUM":   "🟡",
            "LOW":      "🟢"
        }
        icon = icons.get(level, "ℹ️ ")

        print(f"\n{icon} [{level}] ALERT")
        print(f"   {message}")

        if response:
            print(f"\n💬 AutoDiag:")
            for line in response.split("\n"):
                print(f"   {line}")

    def print_response(self, response: str,
                        time_s: float,
                        tok_per_sec: float):
        """Print LLM response with stats"""
        print(f"\n💬 AutoDiag: {response}")
        print(f"   [⏱️  {time_s}s | "
              f"🔥 {tok_per_sec} tok/s]")

    def print_llm_stats(self, stats: dict):
        """Print LLM performance statistics"""
        print("\n📈 LLM PERFORMANCE")
        print("─" * 40)
        print(f"  Total Calls   : {stats.get('total_calls', 0)}")
        print(f"  Avg Speed     : "
              f"{stats.get('avg_tok_per_sec', 0)} tok/s")
        print(f"  Avg Time      : "
              f"{stats.get('avg_time_s', 0)}s")
        print(f"  Total Tokens  : "
              f"{stats.get('total_tokens', 0):,}")

    def print_commands(self):
        """Print available commands"""
        print("\n📖 COMMANDS")
        print("─" * 40)
        commands = [
            ("status",         "Live vehicle status"),
            ("dtc <P0301>",    "Analyze DTC code"),
            ("analyze <file>", "Analyze DLT log file"),
            ("multi <codes>",  "Multi-DTC analysis"),
            ("perf",           "LLM performance stats"),
            ("benchmark",      "Run model benchmarks"),
            ("quit",           "Exit system"),
        ]
        for cmd, desc in commands:
            print(f"  {cmd:<20} → {desc}")
        print()
