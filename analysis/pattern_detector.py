"""
analysis/pattern_detector.py
Multi-system failure pattern detection
"""

import logging
from typing import List, Dict, Optional
from collections import deque
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

KNOWN_PATTERNS = {
    "OVERHEAT_SEQUENCE": {
        "description": "Progressive engine overheating",
        "triggers":    ["coolant_temp > 100", "oil_pressure < 20"],
        "severity":    "CRITICAL",
        "dtcs":        ["P0217", "P0218"]
    },
    "FUEL_SYSTEM_FAILURE": {
        "description": "Fuel delivery failure",
        "triggers":    ["fuel_trim_st > 15", "maf_gs < 2"],
        "severity":    "HIGH",
        "dtcs":        ["P0171", "P0174"]
    },
    "ELECTRICAL_FAILURE": {
        "description": "Charging system failure",
        "triggers":    ["battery_voltage < 12.0"],
        "severity":    "HIGH",
        "dtcs":        ["P0562"]
    },
    "MULTIPLE_MISFIRES": {
        "description": "Widespread ignition failure",
        "triggers":    ["rpm_variance > 10000"],
        "severity":    "HIGH",
        "dtcs":        ["P0300"]
    }
}


class PatternDetector:
    """Detect complex multi-system failure patterns"""

    def __init__(self):
        self.sensor_history = deque(maxlen=100)
        self.dtc_history    = deque(maxlen=50)
        self.event_log      = []

    def add_reading(self, sensors: dict):
        """Add sensor reading to history"""
        self.sensor_history.append({
            **sensors,
            "timestamp": datetime.now().isoformat()
        })

    def add_dtcs(self, dtcs: List[str]):
        """Add DTCs to history"""
        for dtc in dtcs:
            self.dtc_history.append({
                "code":      dtc,
                "timestamp": datetime.now().isoformat()
            })

    def detect_all(self) -> List[Dict]:
        """Run all pattern detections"""
        detected = []
        history  = list(self.sensor_history)

        if not history:
            return detected

        # Check each known pattern
        for pattern_id, pattern in KNOWN_PATTERNS.items():
            result = self._check_pattern(
                pattern_id, pattern, history
            )
            if result:
                detected.append(result)

        # Check temporal DTC patterns
        dtc_pattern = self._check_dtc_storm()
        if dtc_pattern:
            detected.append(dtc_pattern)

        return detected

    def _check_pattern(self,
                        pattern_id: str,
                        pattern: Dict,
                        history: List[Dict]) -> Optional[Dict]:
        """Check if a specific pattern is active"""
        latest = history[-1] if history else {}

        matched_triggers = []
        for trigger in pattern["triggers"]:
            if self._eval_trigger(trigger, latest):
                matched_triggers.append(trigger)

        if not matched_triggers:
            return None

        # Check related DTCs
        recent_dtcs = [
            d["code"]
            for d in list(self.dtc_history)[-10:]
        ]
        dtc_match = any(
            dtc in recent_dtcs
            for dtc in pattern.get("dtcs", [])
        )

        confidence = (
            len(matched_triggers) / len(pattern["triggers"])
        )
        if dtc_match:
            confidence = min(confidence + 0.2, 1.0)

        if confidence < 0.5:
            return None

        return {
            "pattern_id":    pattern_id,
            "description":   pattern["description"],
            "severity":      pattern["severity"],
            "confidence":    round(confidence, 2),
            "triggers_met":  matched_triggers,
            "dtc_match":     dtc_match,
            "timestamp":     datetime.now().isoformat()
        }

    def _eval_trigger(self,
                       trigger: str,
                       sensors: dict) -> bool:
        """Evaluate a trigger condition"""
        try:
            parts = trigger.split()
            if len(parts) != 3:
                return False

            field, op, threshold = parts
            value = sensors.get(field)

            if value is None:
                return False

            value     = float(value)
            threshold = float(threshold)

            ops = {
                ">":  value > threshold,
                "<":  value < threshold,
                ">=": value >= threshold,
                "<=": value <= threshold,
                "==": value == threshold
            }
            return ops.get(op, False)
        except Exception:
            return False

    def _check_dtc_storm(self) -> Optional[Dict]:
        """Detect DTC storm (many codes in short time)"""
        recent_dtcs = [
            d for d in list(self.dtc_history)
            if (datetime.now() -
                datetime.fromisoformat(d["timestamp"])
                ).total_seconds() < 300
        ]

        if len(recent_dtcs) >= 5:
            codes = list(set(
                d["code"] for d in recent_dtcs
            ))
            return {
                "pattern_id":  "DTC_STORM",
                "description": "Multiple fault codes in short period",
                "severity":    "HIGH",
                "confidence":  0.9,
                "dtcs":        codes,
                "count":       len(recent_dtcs),
                "timestamp":   datetime.now().isoformat()
            }
        return None
