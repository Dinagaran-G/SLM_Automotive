"""
analysis/dtc_analyzer.py
Deep DTC code analysis using LLM + rule engine
"""

import logging
from typing import Dict, List
from engine.llm_engine import LLMEngine
from engine.rule_engine import RuleEngine

logger = logging.getLogger(__name__)

# Extended DTC database
DTC_DATABASE = {
    "P0101": {
        "name": "Mass Air Flow Sensor Range/Performance",
        "system": "Engine",
        "severity": "MEDIUM",
        "causes": [
            "Dirty or contaminated MAF sensor",
            "Air intake leak between MAF and throttle",
            "Faulty MAF sensor",
            "Clogged air filter"
        ],
        "safe_to_drive": True,
        "cost_range": "$50 - $350"
    },
    "P0171": {
        "name": "System Too Lean Bank 1",
        "system": "Fuel System",
        "severity": "MEDIUM",
        "causes": [
            "Vacuum leak in intake manifold",
            "Dirty or failing MAF sensor",
            "Clogged fuel injectors",
            "Weak fuel pump"
        ],
        "safe_to_drive": True,
        "cost_range": "$50 - $400"
    },
    "P0300": {
        "name": "Random/Multiple Cylinder Misfire",
        "system": "Ignition",
        "severity": "HIGH",
        "causes": [
            "Worn spark plugs across multiple cylinders",
            "Faulty ignition coil pack",
            "Low fuel pressure",
            "Internal engine damage"
        ],
        "safe_to_drive": False,
        "cost_range": "$150 - $2000"
    },
    "P0301": {
        "name": "Cylinder 1 Misfire Detected",
        "system": "Ignition",
        "severity": "HIGH",
        "causes": [
            "Worn spark plug - Cylinder 1",
            "Defective ignition coil - Cylinder 1",
            "Clogged fuel injector",
            "Low compression"
        ],
        "safe_to_drive": True,
        "cost_range": "$20 - $400"
    },
    "P0420": {
        "name": "Catalyst System Efficiency Below Threshold",
        "system": "Emissions",
        "severity": "MEDIUM",
        "causes": [
            "Failing catalytic converter",
            "Exhaust leak",
            "Faulty oxygen sensor"
        ],
        "safe_to_drive": True,
        "cost_range": "$100 - $2500"
    },
    "P0442": {
        "name": "EVAP System Small Leak",
        "system": "EVAP",
        "severity": "LOW",
        "causes": [
            "Loose gas cap",
            "Cracked EVAP hose",
            "Faulty purge valve"
        ],
        "safe_to_drive": True,
        "cost_range": "$20 - $300"
    },
    "P0562": {
        "name": "System Voltage Low",
        "system": "Electrical",
        "severity": "HIGH",
        "causes": [
            "Failing alternator",
            "Weak battery",
            "Corroded terminals"
        ],
        "safe_to_drive": False,
        "cost_range": "$100 - $800"
    },
    "P0700": {
        "name": "Transmission Control System Malfunction",
        "system": "Transmission",
        "severity": "HIGH",
        "causes": [
            "Faulty TCM",
            "Dirty transmission fluid",
            "Internal transmission fault"
        ],
        "safe_to_drive": False,
        "cost_range": "$200 - $3500"
    },
    "U0100": {
        "name": "Lost Communication With ECM/PCM",
        "system": "Network",
        "severity": "CRITICAL",
        "causes": [
            "ECM failure",
            "CAN bus fault",
            "Damaged wiring"
        ],
        "safe_to_drive": False,
        "cost_range": "$500 - $3000"
    },
    "B0001": {
        "name": "Driver Airbag Deployment Control",
        "system": "SRS/Airbag",
        "severity": "CRITICAL",
        "causes": [
            "Faulty airbag module",
            "Clock spring failure",
            "Wiring harness damage"
        ],
        "safe_to_drive": False,
        "cost_range": "$300 - $2000"
    },
    "C0031": {
        "name": "Left Front Wheel Speed Sensor",
        "system": "ABS",
        "severity": "HIGH",
        "causes": [
            "Faulty sensor",
            "Damaged wiring",
            "Tone ring damage"
        ],
        "safe_to_drive": True,
        "cost_range": "$150 - $400"
    },
}


class DTCAnalyzer:
    """Deep DTC code analysis combining rules + LLM"""

    def __init__(self, llm_engine: LLMEngine):
        self.llm   = llm_engine
        self.rules = RuleEngine()

    def analyze(self,
                 dtc_code: str,
                 vehicle_info: str = "",
                 use_llm: bool = True) -> Dict:
        """
        Analyze a single DTC code.
        Returns combined rule-based + LLM analysis.
        """
        code = dtc_code.upper().strip()

        # Rule-based lookup
        db_info   = DTC_DATABASE.get(code)
        rule_data = self.rules.check_dtcs([code])
        severity  = (rule_data[0]["severity"]
                     if rule_data else "UNKNOWN")

        result = {
            "code":             code,
            "severity":         severity,
            "in_database":      db_info is not None,
            "llm_analysis":     None,
            "database_info":    db_info,
            "vehicle_info":     vehicle_info
        }

        if db_info:
            result["name"]         = db_info["name"]
            result["system"]       = db_info["system"]
            result["safe_to_drive"]= db_info["safe_to_drive"]
            result["cost_range"]   = db_info["cost_range"]
            result["causes"]       = db_info["causes"]

        # LLM deep analysis
        if use_llm:
            context = ""
            if db_info:
                context = (
                    f"Code: {code} - {db_info['name']}\n"
                    f"System: {db_info['system']}\n"
                    f"Known causes: "
                    f"{', '.join(db_info['causes'][:3])}\n"
                    f"Severity: {severity}"
                )
            if vehicle_info:
                context += f"\nVehicle: {vehicle_info}"

            question = (
                f"Analyze OBD-II fault code {code}. "
                f"Explain what it means, the most likely "
                f"causes ranked by probability, whether "
                f"it is safe to drive, diagnostic steps, "
                f"and estimated repair cost."
            )

            llm_result = self.llm.infer(
                question, context, max_tokens=400
            )
            result["llm_analysis"]    = llm_result.get("text")
            result["analysis_time_s"] = llm_result.get("time")
            result["tok_per_sec"]     = llm_result.get(
                "tok_per_sec"
            )

        return result

    def analyze_multiple(self,
                          codes: List[str],
                          vehicle_info: str = "") -> Dict:
        """Analyze multiple DTCs together for correlation"""

        individual = [
            self.analyze(code, vehicle_info, use_llm=False)
            for code in codes
        ]

        # Find worst severity
        priority  = {"CRITICAL": 4, "HIGH": 3,
                     "MEDIUM": 2, "LOW": 1, "UNKNOWN": 0}
        worst     = max(
            individual,
            key=lambda x: priority.get(x["severity"], 0)
        )

        # LLM correlation analysis
        codes_str = ", ".join(codes)
        context   = "\n".join([
            f"{r['code']}: {r.get('name','Unknown')} "
            f"({r['severity']})"
            for r in individual
        ])

        question = (
            f"These {len(codes)} fault codes appeared together: "
            f"{codes_str}. What is the likely common root cause? "
            f"Are these codes related? What is the diagnostic "
            f"priority order? Provide a comprehensive analysis."
        )

        llm_result = self.llm.infer(
            question, context, max_tokens=500
        )

        return {
            "codes":              codes,
            "individual":         individual,
            "worst_severity":     worst["severity"],
            "correlation_analysis": llm_result.get("text"),
            "analysis_time_s":    llm_result.get("time"),
        }

    def quick_severity(self, code: str) -> str:
        """Fast severity lookup without LLM"""
        from config import cfg
        return cfg.DTC_SEVERITY.get(
            code.upper(), "UNKNOWN"
        )
