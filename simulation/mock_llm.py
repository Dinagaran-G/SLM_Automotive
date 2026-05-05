"""
simulation/mock_llm.py
Mock LLM engine for testing without Jetson/GPU.
Returns realistic pre-defined responses instantly.
"""

import time
import random
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# ── PRE-DEFINED AUTOMOTIVE RESPONSES ─────────────

MOCK_RESPONSES = {

    # DTC Responses
    "P0301": """DIAGNOSIS: Cylinder 1 Misfire Detected

SEVERITY: HIGH

ROOT CAUSE: Cylinder 1 is not firing correctly. Most likely causes:
1. Worn/fouled spark plug on cylinder 1 (probability: 35%)
2. Defective ignition coil on cylinder 1 (probability: 28%)
3. Clogged fuel injector on cylinder 1 (probability: 20%)
4. Low compression (probability: 10%)

ACTION: 
- Limit driving to short distances
- Avoid highway speeds
- Visit mechanic within 48 hours
- Risk of catalytic converter damage if ignored

COST: $20-$400 depending on root cause""",

    "P0171": """DIAGNOSIS: Fuel System Too Lean - Bank 1

SEVERITY: MEDIUM

ROOT CAUSE: Engine getting too much air or too little fuel.
Top causes:
1. Vacuum leak in intake manifold (most common)
2. Dirty or failing MAF sensor
3. Clogged fuel injectors
4. Weak fuel pump

ACTION:
- Check gas cap first (tighten firmly)
- Safe to drive short distances
- Get OBD scan for freeze frame data
- Schedule service within 1 week

COST: $50-$400""",

    "P0420": """DIAGNOSIS: Catalytic Converter Efficiency Low

SEVERITY: MEDIUM

ROOT CAUSE: Catalytic converter not converting exhaust gases efficiently.
Causes:
1. Failing catalytic converter (most likely)
2. Faulty downstream O2 sensor
3. Exhaust leak before catalytic converter
4. Engine oil burning (rich mixture damage)

ACTION:
- Safe to drive but emissions will fail test
- Schedule service within 2 weeks
- Avoid extended high-RPM driving

COST: $100-$2500 (catalytic converter replacement most expensive)""",

    "P0562": """DIAGNOSIS: System Voltage Low - Charging System Failure

SEVERITY: HIGH

ROOT CAUSE: Charging system not maintaining adequate voltage.
1. Failing alternator (most likely - 65%)
2. Weak/failed battery (25%)
3. Corroded battery terminals (10%)

ACTION:
⚠️ Do NOT turn off engine if driving
Drive directly to auto parts store or mechanic
Get charging system tested immediately

COST: $100-$800""",

    "P0700": """DIAGNOSIS: Transmission Control System Malfunction

SEVERITY: HIGH

ROOT CAUSE: Transmission ECU has detected an internal fault.
Common causes:
1. Low or dirty transmission fluid
2. Faulty shift solenoid
3. Internal transmission damage
4. TCM (Transmission Control Module) failure

ACTION:
❌ Avoid highway driving
❌ Avoid towing or heavy loads
Visit transmission specialist today
Vehicle may enter limp mode

COST: $200-$3500""",

    "C0031": """DIAGNOSIS: Left Front Wheel Speed Sensor Failure

SEVERITY: HIGH

ROOT CAUSE: Wheel speed sensor signal lost or erratic.
Causes:
1. Faulty wheel speed sensor
2. Damaged sensor wiring/connector
3. Tone ring (reluctor ring) damaged
4. Wheel bearing failure affecting sensor

IMPACT: ABS system partially disabled on left front wheel
Traction control and ESC may be degraded

ACTION:
Drive carefully to mechanic
Avoid hard braking and slippery surfaces

COST: $150-$400""",

    # Sensor Analysis Responses
    "overheat_critical": """⛔ CRITICAL ENGINE OVERHEAT EMERGENCY!

DIAGNOSIS: Engine temperature dangerously high at 115°C+
Oil pressure critically low — severe engine damage risk

IMMEDIATE ACTION (do this RIGHT NOW):
1. Signal and pull over to safe location
2. Turn off engine immediately
3. Do NOT open hood for 30 minutes
4. Do NOT add cold water to hot radiator
5. Call roadside assistance

RISK: Continued driving = warped cylinder head, blown head gasket
Repair cost if engine damaged: $3,000-$8,000+""",

    "overheat_warning": """⚠️ ENGINE TEMPERATURE WARNING

DIAGNOSIS: Coolant temperature elevated at 104°C
Normal range: 85-95°C. You have time to act.

ACTIONS (do these now):
1. Turn off air conditioning immediately
2. Reduce speed — highway driving worsens heating
3. Turn heater ON MAX — helps dissipate engine heat
4. Watch temperature gauge carefully
5. If gauge rises further, pull over safely

Do NOT ignore this warning. Overheating causes
permanent engine damage quickly.""",

    "battery_warning": """⚠️ CHARGING SYSTEM WARNING

DIAGNOSIS: Battery voltage low at 11.6V
Normal: 13.5-14.5V while engine running
This indicates alternator may have failed.

ACTIONS:
1. Do NOT turn off the engine
2. Turn off all non-essential electricals:
   AC, radio, heated seats, rear defroster
3. Drive directly to nearest mechanic or auto parts store
4. If car stalls, it may not restart

WARNING: You may have 20-40 minutes of driving
before battery is completely drained.""",

    "normal_status": """✅ All vehicle systems operating normally.

Current Status: HEALTHY
Engine: Running efficiently at normal temperature
Battery: Charging system functioning correctly
Fuel: Adequate level for continued driving
Brakes: No fault codes detected

No action required. Continue normal driving.
Next recommended service: Check owner's manual for schedule.""",

    # DLT Analysis Responses
    "dlt_fuel": """DLT LOG ANALYSIS - Fuel System

DIAGNOSIS: Progressive fuel delivery failure

SEVERITY: CRITICAL — Vehicle likely entered limp mode

ROOT CAUSE SEQUENCE:
1. Fuel pressure dropped below minimum (280kPa vs 300kPa min)
2. Multiple injectors showed delayed response (>5ms limit)
3. Pressure continued falling to critical 220kPa
4. ECU triggered limp mode to protect engine

PRIMARY FAULT: Failing fuel pump (70% probability)
SECONDARY: Clogged fuel filter restricting flow (25%)

AFFECTED SYSTEMS:
- Fuel injection (primary)
- Engine performance (limp mode active)
- Emissions (rich/lean cycling)

RECOMMENDED ACTIONS:
1. Measure fuel pressure at rail with gauge
2. Test fuel pump current draw and flow rate
3. Replace fuel filter (overdue if >60,000km)
4. Replace fuel pump if pressure below spec

ESTIMATED COST: $200-$600""",

    "dlt_abs": """DLT LOG ANALYSIS - Brake/ABS System

DIAGNOSIS: Left rear wheel speed sensor failure

SEVERITY: HIGH — Safety systems compromised

FAULT CODE: C0035 confirmed in DLT logs

FAILURE SEQUENCE:
1. Sensor signal became erratic (45% variance - abnormal)
2. Complete signal loss from left rear
3. ABS control unit disabled channel 3 (correct fail-safe)
4. ESC now operating with degraded/incomplete data

CURRENT VEHICLE STATUS:
❌ ABS partially disabled (left rear channel)
❌ ESC/Traction control degraded
✅ Normal braking still functional
✅ Other ABS channels operational

RECOMMENDED ACTIONS:
1. Replace left rear wheel speed sensor ($80-$200)
2. Inspect wiring harness for corrosion/damage
3. Check tone ring on wheel hub for damage
4. Clear codes and verify with test drive

DRIVE RECOMMENDATION:
Drive carefully to mechanic.
Avoid hard braking and wet/slippery roads.
COST: $150-$400""",

    # General Q&A
    "general_check": """Based on current vehicle data, your vehicle
appears to be operating within normal parameters.

Key readings are within acceptable ranges:
- Engine temperature: Normal
- Battery voltage: Charging correctly
- No active fault codes detected

For best vehicle health:
✅ Check tire pressure monthly
✅ Oil change per manufacturer schedule
✅ Annual brake inspection recommended

Is there a specific system you would like
me to check or explain?""",

    "maintenance": """MAINTENANCE RECOMMENDATIONS

Based on typical service intervals:

🔴 Check SOON (may be overdue):
- Engine oil and filter change
- Tire rotation

🟡 UPCOMING (schedule within 1 month):
- Air filter inspection
- Battery terminal cleaning

🟢 OK FOR NOW:
- Spark plugs (if recently changed)
- Brake fluid (check age)
- Coolant (check concentration)

Always refer to your owner's manual for
exact intervals specific to your vehicle.
Mileage and driving conditions affect schedules."""
}

# Keyword matching for response selection
KEYWORD_MAP = {
    "P0301": "P0301",
    "P0171": "P0171",
    "P0420": "P0420",
    "P0562": "P0562",
    "P0700": "P0700",
    "C0031": "C0031",
    "critical": "overheat_critical",
    "116":  "overheat_critical",
    "115":  "overheat_critical",
    "112":  "overheat_critical",
    "104":  "overheat_warning",
    "108":  "overheat_warning",
    "11.6": "battery_warning",
    "11.9": "battery_warning",
    "normal": "normal_status",
    "healthy": "normal_status",
    "fuel pressure": "dlt_fuel",
    "injector": "dlt_fuel",
    "wheel speed": "dlt_abs",
    "abs": "dlt_abs",
    "maintenance": "maintenance",
    "service": "maintenance",
    "oil change": "maintenance",
}


class MockLLMEngine:
    """
    Mock LLM that returns realistic pre-defined responses.
    Used for testing without Jetson GPU.
    Simulates realistic response times.
    """

    def __init__(self,
                 simulate_delay: bool = True,
                 min_delay: float = 0.5,
                 max_delay: float = 2.0):
        self.simulate_delay = simulate_delay
        self.min_delay      = min_delay
        self.max_delay      = max_delay
        self.call_count     = 0
        self.total_tokens   = 0
        self.total_time     = 0.0

        logger.info(
            "MockLLMEngine initialized "
            "(simulation mode - no GPU required)"
        )

    def infer(self,
               question: str,
               context:  str = "",
               max_tokens: int = 512,
               timeout: int = 30) -> Dict:
        """Return pre-defined response based on question"""

        self.call_count += 1
        start = time.time()

        # Select appropriate response
        response = self._select_response(
            question, context
        )

        # Simulate processing delay
        if self.simulate_delay:
            delay = random.uniform(
                self.min_delay, self.max_delay
            )
            time.sleep(delay)

        elapsed = time.time() - start
        tokens  = len(response.split())

        # Simulate realistic speed
        sim_speed = random.uniform(28, 42)

        self.total_tokens += tokens
        self.total_time   += elapsed

        return {
            "text":        response,
            "time":        round(elapsed, 2),
            "tokens":      tokens,
            "tok_per_sec": round(sim_speed, 1),
            "success":     True,
            "call":        self.call_count,
            "mode":        "SIMULATION"
        }

    def _select_response(self,
                          question: str,
                          context:  str) -> str:
        """Select best matching pre-defined response"""
        combined = (question + " " + context).upper()

        # Check keywords in order of specificity
        for keyword, response_key in KEYWORD_MAP.items():
            if keyword.upper() in combined:
                response = MOCK_RESPONSES.get(response_key)
                if response:
                    return response

        # Default response
        return MOCK_RESPONSES.get(
            "general_check",
            "Vehicle diagnostic analysis complete. "
            "No critical issues detected."
        )

    def build_prompt(self,
                      user_message: str,
                      context: str = "") -> str:
        """Mock prompt builder"""
        return f"[MOCK] {user_message}"

    def get_stats(self) -> Dict:
        """Return mock performance stats"""
        avg_time  = (self.total_time / self.call_count
                     if self.call_count else 0)
        avg_speed = (self.total_tokens / self.total_time
                     if self.total_time else 0)
        return {
            "total_calls":     self.call_count,
            "total_tokens":    self.total_tokens,
            "total_time_s":    round(self.total_time, 2),
            "avg_time_s":      round(avg_time, 2),
            "avg_tok_per_sec": round(avg_speed, 1),
            "model":           "MockLLM (Simulation Mode)",
            "mode":            "SIMULATION"
        }
