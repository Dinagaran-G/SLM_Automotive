"""
engine/context_builder.py
Build smart context for LLM from vehicle data and logs
Handles context window limitations via chunking
"""

import logging
from typing import List, Dict, Optional
from collections import deque
from ingestion.dlt_parser import DLTMessage

logger = logging.getLogger(__name__)

MAX_CONTEXT_CHARS = 2000   # Safe limit for 4096 token ctx
MAX_LOG_LINES     = 40     # Max DLT lines per LLM call


class ContextBuilder:
    """
    Intelligently builds LLM context from:
    - Vehicle sensor snapshots
    - DLT log messages
    - Alert history
    - DTC codes
    """

    def __init__(self):
        self.sensor_history = deque(maxlen=50)
        self.alert_history  = deque(maxlen=20)

    # ── SENSOR CONTEXT ────────────────────────────

    def add_sensor_reading(self, sensors: dict):
        """Store sensor reading in history"""
        self.sensor_history.append(sensors)

    def build_sensor_context(self,
                               sensors: dict,
                               include_history: bool = True
                               ) -> str:
        """Build sensor context string"""
        lines = []

        # Current readings
        sensor_map = {
            "rpm":             ("RPM",          ""),
            "speed_kmh":       ("Speed",         "km/h"),
            "coolant_temp":    ("Coolant Temp",  "°C"),
            "oil_pressure":    ("Oil Pressure",  "PSI"),
            "battery_voltage": ("Battery",       "V"),
            "fuel_level_pct":  ("Fuel Level",    "%"),
            "maf_gs":          ("MAF",           "g/s"),
            "fuel_trim_st":    ("Fuel Trim ST",  "%"),
            "engine_load":     ("Engine Load",   "%"),
        }

        lines.append("CURRENT SENSOR READINGS:")
        for key, (name, unit) in sensor_map.items():
            val = sensors.get(key)
            if val is not None:
                lines.append(f"  {name}: {val:.1f}{unit}")

        dtcs = sensors.get("active_dtcs", [])
        if dtcs:
            lines.append(f"  Active DTCs: {', '.join(dtcs)}")

        alert_level = sensors.get("alert_level", "NORMAL")
        lines.append(f"  Alert Level: {alert_level}")

        # History trend
        if include_history and len(self.sensor_history) >= 3:
            history = list(self.sensor_history)[-5:]
            temps   = [h.get("coolant_temp")
                       for h in history
                       if h.get("coolant_temp")]
            if len(temps) >= 3:
                trend = temps[-1] - temps[0]
                if abs(trend) > 2:
                    direction = "rising" if trend > 0 else "falling"
                    lines.append(
                        f"\nTREND: Coolant temp "
                        f"{direction} {abs(trend):.1f}°C "
                        f"over last {len(temps)} readings"
                    )

        context = "\n".join(lines)
        return context[:MAX_CONTEXT_CHARS]

    # ── DLT CONTEXT ───────────────────────────────

    def build_dlt_context(self,
                           messages: List[DLTMessage],
                           priority_levels: List[str] = None
                           ) -> str:
        """Build DLT log context for LLM"""
        priority_levels = priority_levels or [
            "FATAL", "ERROR", "WARN"
        ]

        # Prioritize critical messages
        priority_msgs = [
            m for m in messages
            if m.log_level in priority_levels
        ]
        other_msgs = [
            m for m in messages
            if m.log_level not in priority_levels
        ]

        selected = priority_msgs[:MAX_LOG_LINES]
        if len(selected) < MAX_LOG_LINES:
            remaining = MAX_LOG_LINES - len(selected)
            selected += other_msgs[:remaining]

        selected.sort(key=lambda m: m.timestamp)

        lines = ["DLT LOG ENTRIES:"]
        for msg in selected:
            lines.append(f"  {msg.to_compact_string()}")

        # Summarize DTCs found
        all_dtcs = list(set(
            dtc
            for msg in selected
            for dtc in msg.dtcs
        ))
        if all_dtcs:
            lines.append(
                f"\nDTCs IN LOGS: {', '.join(all_dtcs)}"
            )

        # Count by level
        level_counts = {}
        for msg in messages:
            level_counts[msg.log_level] = \
                level_counts.get(msg.log_level, 0) + 1

        lines.append(
            f"\nTOTAL: {len(messages)} messages | "
            + " | ".join(
                f"{k}:{v}"
                for k, v in sorted(level_counts.items())
            )
        )

        context = "\n".join(lines)
        return context[:MAX_CONTEXT_CHARS]

    def build_window_context(self, window_summary: Dict) -> str:
        """Build compact context from a preprocessed DLT time window."""
        lines = ["DLT WINDOW SUMMARY:"]
        lines.append(
            f"  Window: {window_summary.get('window_start')} -> "
            f"{window_summary.get('window_end')}"
        )
        lines.append(
            f"  Total: {window_summary.get('count', 0)} | "
            f"Critical: {window_summary.get('critical_count', 0)} | "
            f"Warning: {window_summary.get('warning_count', 0)}"
        )

        top_templates = window_summary.get("top_templates", [])
        if top_templates:
            lines.append("  Top templates:")
            for template_id, count in top_templates[:5]:
                lines.append(f"    {template_id}: {count}")

        dtcs = window_summary.get("dtcs", [])
        if dtcs:
            lines.append(f"  DTCs: {', '.join(dtcs)}")

        anomalies = window_summary.get("anomalies", [])
        if anomalies:
            lines.append("  Anomalies:")
            for anom in anomalies[:5]:
                lines.append(
                    f"    {anom.get('category')} "
                    f"score={anom.get('score')} "
                    f"detail={anom.get('detail')}"
                )

        context = "\n".join(lines)
        return context[:MAX_CONTEXT_CHARS]

    # ── LOG FILE SUMMARY ──────────────────────────

    def summarize_log_file(self,
                            messages: List[DLTMessage]
                            ) -> str:
        """
        Summarize large log file to fit context window.
        Extracts key stats and critical events.
        """
        if not messages:
            return "No log messages found."

        # Statistics
        total     = len(messages)
        fatals    = [m for m in messages if m.is_critical]
        errors    = [m for m in messages if m.is_error
                     and not m.is_critical]
        all_dtcs  = list(set(
            dtc
            for m in messages
            for dtc in m.dtcs
        ))
        all_apps  = list(set(m.app_id for m in messages))
        all_ecus  = list(set(m.ecu_id for m in messages))

        # Time range
        start_ts = messages[0].timestamp.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        end_ts   = messages[-1].timestamp.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        duration = (
            messages[-1].timestamp - messages[0].timestamp
        ).total_seconds() / 60

        # Sensor extremes
        sensor_data = {}
        for msg in messages:
            for key, val in msg.sensor_values.items():
                if key not in sensor_data:
                    sensor_data[key] = []
                sensor_data[key].append(val)

        lines = [
            f"LOG SUMMARY",
            f"Period: {start_ts} to {end_ts} "
            f"({duration:.1f} minutes)",
            f"Total messages: {total:,}",
            f"FATAL: {len(fatals)} | ERROR: {len(errors)}",
            f"ECUs: {', '.join(all_ecus)}",
            f"Apps: {', '.join(all_apps)}",
            f"DTCs found: "
            f"{', '.join(all_dtcs) if all_dtcs else 'None'}",
        ]

        if sensor_data:
            lines.append("\nSENSOR EXTREMES:")
            for sensor, vals in sensor_data.items():
                lines.append(
                    f"  {sensor}: "
                    f"min={min(vals):.1f} "
                    f"max={max(vals):.1f} "
                    f"avg={sum(vals)/len(vals):.1f}"
                )

        if fatals:
            lines.append("\nCRITICAL EVENTS (first 5):")
            for msg in fatals[:5]:
                lines.append(
                    f"  [{msg.timestamp.strftime('%H:%M:%S')}]"
                    f" {msg.app_id}: {msg.payload[:80]}"
                )

        context = "\n".join(lines)
        return context[:MAX_CONTEXT_CHARS]

    # ── ALERT CONTEXT ─────────────────────────────

    def add_alert(self, alert: dict):
        """Store alert in history"""
        self.alert_history.append(alert)

    def get_recent_alerts_summary(self) -> str:
        """Summarize recent alerts for context"""
        if not self.alert_history:
            return ""
        lines = ["RECENT ALERTS:"]
        for alert in list(self.alert_history)[-5:]:
            lines.append(
                f"  [{alert.get('level','?')}] "
                f"{alert.get('message','')}"
            )
        return "\n".join(lines)
