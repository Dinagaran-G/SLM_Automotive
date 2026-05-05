"""
engine/rule_engine.py
Fast deterministic rule-based diagnostic engine.
No LLM needed - instant results for known conditions.
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    """A diagnostic alert"""
    level:      str          # CRITICAL, HIGH, WARNING, MEDIUM, LOW
    sensor:     str
    value:      float
    unit:       str
    message:    str
    needs_llm:  bool = True
    pattern:    Optional[str] = None


class RuleEngine:
    """
    Instant rule-based checks for sensor thresholds,
    DTC severity, and multi-sensor patterns.
    Response time: <1ms
    """

    def __init__(self):
        from config import cfg
        self.thresholds   = cfg.THRESHOLDS
        self.dtc_severity = cfg.DTC_SEVERITY

    # ── SENSOR CHECKS ─────────────────────────────

    def check_sensors(self,
                       sensor_data: dict) -> List[Alert]:
        """Check all sensors against thresholds"""
        alerts = []

        for sensor, value in sensor_data.items():
            if sensor not in self.thresholds:
                continue
            if value is None:
                continue

            thresh   = self.thresholds[sensor]
            unit     = thresh["unit"]
            is_low   = thresh.get("low", False)
            norm_min, norm_max = thresh["normal"]
            warn_min, warn_max = thresh["warning"]
            crit_min, crit_max = thresh["critical"]

            # Check high side
            if not is_low and value > norm_max:
                if value > warn_max:
                    level = "CRITICAL"
                else:
                    level = "WARNING"
                alerts.append(Alert(
                    level=level,
                    sensor=sensor,
                    value=value,
                    unit=unit,
                    message=(
                        f"{sensor} HIGH: {value:.1f}{unit} "
                        f"(normal max: {norm_max}{unit})"
                    )
                ))

            # Check low side
            elif is_low and value < norm_min:
                if value < warn_min:
                    level = "CRITICAL"
                else:
                    level = "WARNING"
                alerts.append(Alert(
                    level=level,
                    sensor=sensor,
                    value=value,
                    unit=unit,
                    message=(
                        f"{sensor} LOW: {value:.1f}{unit} "
                        f"(normal min: {norm_min}{unit})"
                    )
                ))

        return alerts

    # ── DTC CHECKS ────────────────────────────────

    def check_dtcs(self,
                    dtc_codes: List[str]) -> List[Dict]:
        """Classify DTC codes by severity"""
        results = []
        for code in dtc_codes:
            severity = self.dtc_severity.get(
                code.upper(), "UNKNOWN"
            )
            results.append({
                "code":     code.upper(),
                "severity": severity,
                "known":    severity != "UNKNOWN",
                "needs_llm": True
            })
        return results

    # ── PATTERN DETECTION ─────────────────────────

    def detect_patterns(self,
                         history: List[dict]) -> List[Alert]:
        """Detect multi-sensor patterns over time"""
        patterns = []

        if len(history) < 3:
            return patterns

        # Pattern 1: Rising coolant temperature
        temps = [
            h.get("coolant_temp")
            for h in history[-5:]
            if h.get("coolant_temp")
        ]
        if len(temps) >= 3:
            trend = temps[-1] - temps[0]
            if trend > 5:
                patterns.append(Alert(
                    level="WARNING",
                    sensor="coolant_temp_trend",
                    value=trend,
                    unit="°C/5readings",
                    message=(
                        f"Coolant temp rising: "
                        f"+{trend:.1f}°C trend detected"
                    ),
                    pattern="COOLANT_RISING"
                ))

        # Pattern 2: RPM instability (misfire)
        rpms = [
            h.get("rpm")
            for h in history[-10:]
            if h.get("rpm")
        ]
        if len(rpms) >= 5:
            avg = sum(rpms) / len(rpms)
            var = sum((r - avg)**2 for r in rpms) / len(rpms)
            if var > 10000 and avg < 1000:
                patterns.append(Alert(
                    level="WARNING",
                    sensor="rpm_stability",
                    value=var,
                    unit="variance",
                    message=(
                        "RPM instability at idle - "
                        "possible misfire"
                    ),
                    pattern="RPM_UNSTABLE"
                ))

        # Pattern 3: Low oil + High temp = CRITICAL
        latest = history[-1]
        oil  = latest.get("oil_pressure", 999)
        temp = latest.get("coolant_temp", 0)
        if oil < 20 and temp > 100:
            patterns.append(Alert(
                level="CRITICAL",
                sensor="multi_fault",
                value=0,
                unit="",
                message=(
                    "CRITICAL: Low oil pressure AND "
                    "high coolant temperature together!"
                ),
                pattern="LOW_OIL_HIGH_TEMP"
            ))

        # Pattern 4: Battery draining
        volts = [
            h.get("battery_voltage")
            for h in history[-8:]
            if h.get("battery_voltage")
        ]
        if len(volts) >= 4:
            volt_trend = volts[-1] - volts[0]
            if volt_trend < -0.5:
                patterns.append(Alert(
                    level="WARNING",
                    sensor="battery_voltage_trend",
                    value=volt_trend,
                    unit="V/8readings",
                    message=(
                        f"Battery voltage dropping: "
                        f"{volt_trend:.2f}V trend"
                    ),
                    pattern="BATTERY_DRAINING"
                ))

        return patterns

    # ── OVERALL ASSESSMENT ────────────────────────

    def get_worst_level(self,
                         alerts: List) -> str:
        """Get worst alert level from list"""
        priority = {
            "CRITICAL": 4,
            "HIGH":     3,
            "WARNING":  2,
            "MEDIUM":   1,
            "LOW":      0,
            "NORMAL":   0
        }
        if not alerts:
            return "NORMAL"
        return max(
            [a.level if hasattr(a, "level")
             else a.get("level", "NORMAL")
             for a in alerts],
            key=lambda l: priority.get(l, 0)
        )
