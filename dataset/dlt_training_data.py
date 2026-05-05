"""
dataset/dlt_training_data.py
Comprehensive DLT log → DTC extraction training samples.
Generates instruction-response pairs for fine-tuning
Phi-3.5 to analyze DLT logs and identify DTCs.
"""

# ─────────────────────────────────────────────────
# DLT LOG → DTC ANALYSIS TRAINING SAMPLES
# Each sample: raw DLT log + expected analysis
# ─────────────────────────────────────────────────

DLT_DTC_SAMPLES = [

    # ── 1. OVERHEATING → P0217 ────────────────────
    {
        "log": (
            "000001 2026/04/14 10:22:01 ECU1 ENGI DIAG INFO System initialization complete\n"
            "000002 2026/04/14 10:22:03 ECU1 ENGI DIAG INFO Self-test passed: all checks OK\n"
            "000003 2026/04/14 10:22:15 ECU1 ENGI COOL WARN Coolant temperature rising: 101.2°C (threshold: 100°C)\n"
            "000004 2026/04/14 10:22:18 ECU1 ENGI COOL WARN Coolant temperature high: 108.5°C\n"
            "000005 2026/04/14 10:22:22 ECU1 ENGI COOL ERROR Coolant temperature critical: 116.3°C (max: 110°C)\n"
            "000006 2026/04/14 10:22:24 ECU1 ENGI DIAG ERROR Oil pressure low: 17.2PSI (min: 25PSI)\n"
            "000007 2026/04/14 10:22:26 ECU1 ENGI COOL FATAL Engine overtemp! Coolant: 118.1°C - emergency shutdown risk"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify any DTCs",
            "What fault codes are indicated by these ECU logs?",
            "Review this DLT log and tell me what's wrong",
            "Parse these DLT messages for diagnostic trouble codes",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Engine Overheating\n\n"
            "IDENTIFIED DTCs:\n"
            "  ⛔ P0217 — Engine Coolant Over Temperature Condition\n"
            "     Source: ECU1 ENGI COOL (lines 3-5, 7)\n"
            "     Evidence: Coolant rose from 101.2°C → 118.1°C, exceeding 110°C max\n\n"
            "  🔴 P0520 — Engine Oil Pressure Sensor/Switch Circuit\n"
            "     Source: ECU1 ENGI DIAG (line 6)\n"
            "     Evidence: Oil pressure 17.2 PSI, below 25 PSI minimum\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Coolant crossed 100°C warning threshold (WARN)\n"
            "  2. Continued rising to 108.5°C (WARN)\n"
            "  3. Exceeded 110°C critical max (ERROR) → P0217 stored\n"
            "  4. Oil pressure dropped to 17.2 PSI (ERROR) → secondary thermal effect\n"
            "  5. 118.1°C reached — FATAL, emergency shutdown risk\n\n"
            "ROOT CAUSE: Cooling system failure — likely failed water pump, stuck thermostat, or coolant leak. "
            "Low oil pressure is secondary (oil thins at extreme temps).\n\n"
            "SEVERITY: CRITICAL\n"
            "SAFE TO DRIVE: NO — engine damage imminent\n\n"
            "ACTION:\n"
            "  1. Pull over and shut off engine immediately\n"
            "  2. Do NOT open radiator cap while hot\n"
            "  3. Wait 30+ minutes for cooldown\n"
            "  4. Check coolant level after cooling\n"
            "  5. Tow to mechanic — do not restart\n\n"
            "ESTIMATED COST: $200–$1,500 (thermostat $200, water pump $400–$800, head gasket $1,500+)"
        ),
    },

    # ── 2. ABS SENSOR FAILURE → C0035 ─────────────
    {
        "log": (
            "000001 2026/04/14 09:15:30 ECU1 ENGI DIAG INFO System initialization complete\n"
            "000002 2026/04/14 09:15:32 ECU2 BRAK ABS INFO ABS self-test passed: all wheel sensors OK\n"
            "000003 2026/04/14 09:15:45 ECU2 BRAK ABS WARN Left rear wheel speed sensor erratic: variance 45%\n"
            "000004 2026/04/14 09:15:46 ECU2 BRAK ABS ERROR Left rear wheel speed signal lost\n"
            "000005 2026/04/14 09:15:47 ECU2 BRAK ABS ERROR C0035 Left rear wheel speed sensor circuit failure\n"
            "000006 2026/04/14 09:15:48 ECU2 BRAK ABS ERROR ABS control unit: disabling channel 3\n"
            "000007 2026/04/14 09:15:49 ECU2 BRAK STAB WARN ESC traction control degraded — reduced capability"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify any DTCs",
            "What DTCs are stored from these brake ECU logs?",
            "Parse this DLT data for fault codes and diagnosis",
            "My ABS light came on. Here are the DLT logs — what DTCs are present?",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — ABS Wheel Speed Sensor Failure\n\n"
            "IDENTIFIED DTCs:\n"
            "  🔴 C0035 — Left Rear Wheel Speed Sensor Circuit Failure\n"
            "     Source: ECU2 BRAK ABS (line 5 — explicitly logged)\n"
            "     Evidence: Sensor variance 45% → signal lost → circuit failure\n\n"
            "RELATED SYSTEM IMPACTS:\n"
            "  ⚠️ ABS channel 3 disabled (left rear)\n"
            "  ⚠️ ESC/Traction control operating in degraded mode\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Left rear wheel speed sensor became erratic (45% variance)\n"
            "  2. Sensor signal completely lost\n"
            "  3. ECU stored C0035 and disabled ABS channel 3 (fail-safe)\n"
            "  4. ESC entered degraded mode due to missing wheel speed data\n\n"
            "ROOT CAUSE: Failed left rear wheel speed sensor, damaged wiring harness, or corroded connector. "
            "Could also indicate worn wheel bearing affecting sensor air gap.\n\n"
            "SEVERITY: HIGH — Safety systems compromised\n"
            "SAFE TO DRIVE: YES, with extreme caution — normal braking works but ABS/ESC are degraded\n\n"
            "ACTION:\n"
            "  1. Drive carefully to mechanic today\n"
            "  2. Avoid hard braking and wet/icy roads\n"
            "  3. Replace left rear wheel speed sensor\n"
            "  4. Inspect wiring and connector for corrosion\n"
            "  5. Check wheel bearing for play\n\n"
            "ESTIMATED COST: $150–$400 (sensor $50–$150, labor $100–$250)"
        ),
    },

    # ── 3. FUEL SYSTEM FAILURE → P0087, P0201 ─────
    {
        "log": (
            "000001 2026/04/14 14:23:40 ECU1 ENGI DIAG INFO Voltage level nominal\n"
            "000002 2026/04/14 14:23:42 ECU1 ENGI DIAG INFO Sensor calibration verified\n"
            "000003 2026/04/14 14:23:45 ECU1 ENGI FUEL WARN Fuel pressure below threshold: 280kPa (min: 300kPa)\n"
            "000004 2026/04/14 14:23:46 ECU1 ENGI FUEL ERROR Injector 1 response time exceeded: 8.2ms (max: 5.0ms)\n"
            "000005 2026/04/14 14:23:47 ECU1 ENGI FUEL ERROR Injector 2 response time exceeded: 7.8ms (max: 5.0ms)\n"
            "000006 2026/04/14 14:23:48 ECU1 ENGI DIAG WARN Multiple injector faults — entering limp mode\n"
            "000007 2026/04/14 14:23:50 ECU1 ENGI FUEL FATAL Fuel rail pressure critical: 220kPa — fuel pump failure suspected"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify any DTCs",
            "What fault codes can be extracted from these fuel system logs?",
            "DLT log shows fuel issues — what DTCs should be stored?",
            "My car went into limp mode. Here are the DLT logs — diagnose please",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Fuel System Failure\n\n"
            "IDENTIFIED DTCs:\n"
            "  ⛔ P0087 — Fuel Rail/System Pressure Too Low\n"
            "     Source: ECU1 ENGI FUEL (lines 3, 7)\n"
            "     Evidence: Fuel pressure dropped from 280kPa to 220kPa (min: 300kPa)\n\n"
            "  🔴 P0201 — Injector Circuit/Open Cylinder 1\n"
            "     Source: ECU1 ENGI FUEL (line 4)\n"
            "     Evidence: Injector 1 response time 8.2ms (max: 5.0ms)\n\n"
            "  🔴 P0202 — Injector Circuit/Open Cylinder 2\n"
            "     Source: ECU1 ENGI FUEL (line 5)\n"
            "     Evidence: Injector 2 response time 7.8ms (max: 5.0ms)\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Fuel pressure dropped below 300kPa threshold (WARN)\n"
            "  2. Injector 1 response degraded at 8.2ms (ERROR)\n"
            "  3. Injector 2 response degraded at 7.8ms (ERROR)\n"
            "  4. ECU entered limp mode due to multiple injector faults\n"
            "  5. Fuel pressure reached critical 220kPa — fuel pump failure likely\n\n"
            "ROOT CAUSE: Failing fuel pump unable to maintain rail pressure. "
            "Injector response degradation is secondary — caused by insufficient fuel pressure, not injector failure.\n\n"
            "SEVERITY: CRITICAL — Vehicle in limp mode\n"
            "SAFE TO DRIVE: NO — fuel starvation risk, engine could stall\n\n"
            "ACTION:\n"
            "  1. Do not drive at highway speed\n"
            "  2. Test fuel pump pressure at the rail\n"
            "  3. Replace fuel filter (often overlooked)\n"
            "  4. Replace fuel pump if pressure below spec\n"
            "  5. Re-test injectors after pump replacement\n\n"
            "ESTIMATED COST: $200–$600 (fuel pump $150–$400, filter $30–$80, labor $100–$200)"
        ),
    },

    # ── 4. MISFIRE → P0301 ────────────────────────
    {
        "log": (
            "000001 2026/04/14 11:05:10 ECU1 ENGI DIAG INFO CAN bus communication established\n"
            "000002 2026/04/14 11:05:12 ECU1 ENGI DIAG INFO Watchdog timer reset\n"
            "000003 2026/04/14 11:05:30 ECU1 ENGI IGN WARN Misfire detected: Cylinder 1 count=12\n"
            "000004 2026/04/14 11:05:45 ECU1 ENGI IGN WARN Misfire detected: Cylinder 1 count=28\n"
            "000005 2026/04/14 11:06:02 ECU1 ENGI IGN ERROR P0301 Cylinder 1 misfire exceeded threshold: count=47\n"
            "000006 2026/04/14 11:06:05 ECU1 ENGI FUEL WARN Fuel trim high: STFT=+18.5% compensating misfire\n"
            "000007 2026/04/14 11:06:08 ECU1 ENGI DIAG ERROR MIL activation: P0301 stored in fault memory"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify any DTCs",
            "What fault codes are present in these ignition system logs?",
            "DLT shows misfire — extract DTCs and diagnose",
            "Engine is rough. Here are the ECU logs — what's going on?",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Cylinder 1 Misfire\n\n"
            "IDENTIFIED DTCs:\n"
            "  🔴 P0301 — Cylinder 1 Misfire Detected\n"
            "     Source: ECU1 ENGI IGN (line 5 — explicitly logged)\n"
            "     Evidence: Misfire count escalated from 12 → 28 → 47, exceeding threshold\n"
            "     Confirmed: MIL activated, P0301 stored in fault memory (line 7)\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ⚠️ Short-term fuel trim at +18.5% — ECU compensating for lean mixture on Cyl 1\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Initial misfire detection on Cylinder 1 (count=12)\n"
            "  2. Misfire rate increasing (count=28) — intermittent fault worsening\n"
            "  3. Threshold exceeded (count=47) → P0301 stored\n"
            "  4. ECU increased fuel trim +18.5% trying to compensate\n"
            "  5. MIL (check engine light) activated\n\n"
            "ROOT CAUSE (ranked by probability):\n"
            "  1. Worn/fouled spark plug on Cylinder 1 (45%)\n"
            "  2. Failed ignition coil on Cylinder 1 (30%)\n"
            "  3. Clogged fuel injector Cylinder 1 (15%)\n"
            "  4. Low compression Cylinder 1 (10%)\n\n"
            "SEVERITY: HIGH\n"
            "SAFE TO DRIVE: YES, with caution — avoid hard acceleration\n\n"
            "ACTION:\n"
            "  1. Replace spark plug on Cylinder 1\n"
            "  2. Swap ignition coil from known-good cylinder to test\n"
            "  3. If misfire follows coil → replace coil\n"
            "  4. If misfire stays → test injector and compression\n"
            "  5. Visit mechanic within 48 hours\n\n"
            "ESTIMATED COST: $20–$400 (spark plug $10–$30, coil $50–$150, injector $100–$300)"
        ),
    },

    # ── 5. BATTERY / CHARGING → P0562 ─────────────
    {
        "log": (
            "000001 2026/04/14 16:30:00 ECU1 ENGI DIAG INFO System initialization complete\n"
            "000002 2026/04/14 16:30:02 ECU4 BATT VOLT INFO Battery voltage nominal: 14.1V\n"
            "000003 2026/04/14 16:30:20 ECU4 BATT VOLT WARN Battery voltage dropping: 12.8V (normal: >13.5V)\n"
            "000004 2026/04/14 16:30:25 ECU4 BATT CHRG WARN Alternator output low: 12.2V (expected: 13.8-14.8V)\n"
            "000005 2026/04/14 16:30:35 ECU4 BATT VOLT ERROR P0562 System voltage low: 11.6V\n"
            "000006 2026/04/14 16:30:40 ECU4 BATT CURR ERROR Charging current zero: alternator not charging\n"
            "000007 2026/04/14 16:30:50 ECU4 BATT CHRG FATAL Critical voltage: 11.2V — electrical system failure imminent"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify any DTCs",
            "What DTCs does this battery ECU log contain?",
            "DLT shows voltage issues — extract fault codes",
            "Battery light came on. Parse these DLT logs for DTCs",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Charging System Failure\n\n"
            "IDENTIFIED DTCs:\n"
            "  🔴 P0562 — System Voltage Low\n"
            "     Source: ECU4 BATT VOLT (line 5 — explicitly logged)\n"
            "     Evidence: Voltage dropped from 14.1V → 12.8V → 11.6V → 11.2V\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ⚠️ Alternator output fell to 12.2V (expected 13.8–14.8V)\n"
            "  ⚠️ Charging current at zero — alternator completely failed\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Normal start at 14.1V (alternator charging)\n"
            "  2. Voltage dropped to 12.8V — alternator output declining\n"
            "  3. Alternator output 12.2V — below charging threshold\n"
            "  4. P0562 stored at 11.6V (ERROR)\n"
            "  5. Charging current zero — alternator not functioning\n"
            "  6. Critical 11.2V — vehicle running on battery alone, will die soon\n\n"
            "ROOT CAUSE: Alternator failure (most likely). Battery is draining because alternator "
            "has stopped charging. Could be failed diode rectifier, worn brushes, or broken serpentine belt.\n\n"
            "SEVERITY: HIGH\n"
            "SAFE TO DRIVE: NO — do NOT turn off engine, it may not restart\n\n"
            "ACTION:\n"
            "  1. Turn off all non-essential electrical loads (AC, radio, heated seats)\n"
            "  2. Keep engine running — do NOT shut off\n"
            "  3. Drive directly to nearest mechanic\n"
            "  4. If engine stalls, call roadside assistance\n"
            "  5. Replace alternator and test battery condition\n\n"
            "ESTIMATED COST: $300–$700 (alternator $200–$500, belt $30–$80, labor $100–$200)"
        ),
    },

    # ── 6. TRANSMISSION → P0700, P0741 ────────────
    {
        "log": (
            "000001 2026/04/14 12:00:00 ECU1 ENGI DIAG INFO Engine operating normally\n"
            "000002 2026/04/14 12:00:05 ECU3 TRNS SHFT WARN Gear shift response delayed: 450ms (normal: <200ms)\n"
            "000003 2026/04/14 12:00:12 ECU3 TRNS TORQ WARN Torque converter slip detected: 8.5%\n"
            "000004 2026/04/14 12:00:20 ECU3 TRNS TEMP ERROR Transmission fluid temperature high: 138°C (max: 120°C)\n"
            "000005 2026/04/14 12:00:25 ECU3 TRNS SHFT ERROR P0741 Torque converter clutch circuit performance\n"
            "000006 2026/04/14 12:00:30 ECU3 TRNS SHFT FATAL P0700 Transmission control system malfunction — limp mode"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify any DTCs",
            "What transmission fault codes are in these DLT logs?",
            "Transmission shifting rough — parse these ECU logs for DTCs",
            "Car went into limp mode. DLT logs attached — what DTCs were stored?",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Transmission System Failure\n\n"
            "IDENTIFIED DTCs:\n"
            "  🔴 P0741 — Torque Converter Clutch Circuit Performance\n"
            "     Source: ECU3 TRNS SHFT (line 5 — explicitly logged)\n"
            "     Evidence: Torque converter slip 8.5%, shift delay 450ms\n\n"
            "  ⛔ P0700 — Transmission Control System Malfunction\n"
            "     Source: ECU3 TRNS SHFT (line 6 — explicitly logged)\n"
            "     Evidence: TCM detected system-level fault, entered limp mode\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ⚠️ Transmission fluid temperature 138°C (max 120°C) — overheating\n"
            "  ⚠️ Gear shift delay 450ms (normal <200ms)\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Gear shifts became delayed (450ms vs normal 200ms)\n"
            "  2. Torque converter clutch slipping at 8.5%\n"
            "  3. Transmission fluid overheated to 138°C\n"
            "  4. P0741 stored — TCC circuit performance degraded\n"
            "  5. P0700 stored — TCM entered limp mode (safety fail-safe)\n\n"
            "ROOT CAUSE: Torque converter clutch failure causing excessive slip and heat. "
            "The fluid temperature rise is secondary — caused by TCC slip generating heat.\n\n"
            "SEVERITY: HIGH\n"
            "SAFE TO DRIVE: NO — transmission in limp mode, risk of further damage\n\n"
            "ACTION:\n"
            "  1. Do not drive at highway speeds\n"
            "  2. Check transmission fluid level and condition\n"
            "  3. If fluid is dark/burnt → internal damage likely\n"
            "  4. Visit transmission specialist today\n"
            "  5. May need torque converter replacement or transmission rebuild\n\n"
            "ESTIMATED COST: $300–$2,800 (TCC solenoid $200–$500, torque converter $800–$1,500, rebuild $2,000–$3,500)"
        ),
    },

    # ── 7. MULTI-FAULT → P0217, P0520, U0100 ─────
    {
        "log": (
            "000001 2026/04/14 15:10:00 ECU1 ENGI DIAG INFO System initialization complete\n"
            "000002 2026/04/14 15:10:05 ECU1 ENGI COOL ERROR Coolant temp critical: 112°C\n"
            "000003 2026/04/14 15:10:08 ECU1 ENGI DIAG ERROR Oil pressure critical: 15PSI\n"
            "000004 2026/04/14 15:10:12 ECU4 BATT VOLT ERROR System voltage low: 11.9V\n"
            "000005 2026/04/14 15:10:15 ECU1 ENGI COOL FATAL Engine overtemp AND low oil pressure: emergency stop required\n"
            "000006 2026/04/14 15:10:18 ECU4 BATT CHRG FATAL Charging system failure concurrent with engine faults\n"
            "000007 2026/04/14 15:10:20 ECU1 ENGI DIAG FATAL Multiple critical faults: U0100 ECM communication lost"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify all DTCs",
            "Multiple warnings on dash — parse these DLT logs for all fault codes",
            "What DTCs are stored in this multi-fault DLT log?",
            "Car shut down. These are the DLT logs — list all fault codes and diagnose",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Multiple Critical Faults\n\n"
            "IDENTIFIED DTCs:\n"
            "  ⛔ P0217 — Engine Coolant Over Temperature\n"
            "     Source: ECU1 ENGI COOL (lines 2, 5)\n"
            "     Evidence: Coolant 112°C, exceeds 110°C max\n\n"
            "  ⛔ P0520 — Engine Oil Pressure Sensor/Switch Circuit\n"
            "     Source: ECU1 ENGI DIAG (line 3)\n"
            "     Evidence: Oil pressure 15 PSI, below 25 PSI minimum\n\n"
            "  🔴 P0562 — System Voltage Low\n"
            "     Source: ECU4 BATT VOLT (line 4)\n"
            "     Evidence: System voltage 11.9V, below 12.4V threshold\n\n"
            "  ⛔ U0100 — Lost Communication With ECM/PCM\n"
            "     Source: ECU1 ENGI DIAG (line 7 — explicitly logged)\n"
            "     Evidence: ECM communication lost amid multiple faults\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Coolant reached 112°C (CRITICAL) → P0217\n"
            "  2. Oil pressure dropped to 15 PSI → P0520 (thermal thinning)\n"
            "  3. Battery voltage low at 11.9V → P0562\n"
            "  4. Combined thermal + electrical stress\n"
            "  5. ECM communication lost → U0100 (possible ECM thermal shutdown)\n\n"
            "ROOT CAUSE ANALYSIS:\n"
            "  Primary: Cooling system failure caused overheating → P0217\n"
            "  Secondary: Oil thinned due to heat → P0520\n"
            "  Tertiary: Alternator struggling or ECU power fault → P0562\n"
            "  Cascading: ECM lost communication under combined stress → U0100\n\n"
            "  These codes share a common root: cooling system failure triggered a cascade.\n\n"
            "SEVERITY: CRITICAL — Multiple system failures\n"
            "SAFE TO DRIVE: ABSOLUTELY NOT — vehicle must be towed\n\n"
            "ACTION:\n"
            "  1. DO NOT attempt to restart\n"
            "  2. Call roadside assistance / tow truck\n"
            "  3. Professional diagnosis required for:\n"
            "     - Cooling system (water pump, thermostat, radiator)\n"
            "     - Oil system (pressure, level, pump)\n"
            "     - Electrical system (alternator, wiring)\n"
            "     - ECM integrity check\n\n"
            "ESTIMATED COST: $1,000–$5,000+ depending on engine damage"
        ),
    },

    # ── 8. CAN BUS ERROR → U0100, U0101 ──────────
    {
        "log": (
            "000001 2026/04/14 08:00:00 ECU1 ENGI DIAG INFO System initialization complete\n"
            "000002 2026/04/14 08:00:05 ECU1 ENGI DIAG WARN CAN bus error frame detected: count 5\n"
            "000003 2026/04/14 08:00:10 ECU1 ENGI DIAG ERROR CAN bus error rate exceeded: 15 errors/sec\n"
            "000004 2026/04/14 08:00:12 ECU3 TRNS SHFT ERROR Lost communication with ECM — using default shift map\n"
            "000005 2026/04/14 08:00:15 ECU2 BRAK ABS ERROR Lost communication with ECM — ABS standalone mode\n"
            "000006 2026/04/14 08:00:18 ECU1 ENGI DIAG FATAL CAN bus off-state: communication failure\n"
            "000007 2026/04/14 08:00:20 ECU1 ENGI DIAG FATAL U0100 ECM/PCM communication lost — multiple ECU isolation"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify all DTCs",
            "CAN bus errors in DLT log — what fault codes are present?",
            "Multiple warning lights on. Parse these DLT logs",
            "What DTCs are stored from this communication failure?",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — CAN Bus Communication Failure\n\n"
            "IDENTIFIED DTCs:\n"
            "  ⛔ U0100 — Lost Communication With ECM/PCM\n"
            "     Source: ECU1 ENGI DIAG (line 7 — explicitly logged)\n"
            "     Evidence: CAN bus entered off-state, ECM isolated\n\n"
            "  🔴 U0101 — Lost Communication With TCM\n"
            "     Source: ECU3 TRNS SHFT (line 4)\n"
            "     Evidence: Transmission ECU lost communication with ECM\n\n"
            "RELATED SYSTEM IMPACTS:\n"
            "  ⚠️ Transmission using default shift map (degraded shifting)\n"
            "  ⚠️ ABS operating in standalone mode (limited function)\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. CAN bus error frames detected (5 errors initially)\n"
            "  2. Error rate escalated to 15 errors/sec (well above normal)\n"
            "  3. Transmission ECU lost ECM communication → default mode\n"
            "  4. ABS ECU lost ECM communication → standalone mode\n"
            "  5. CAN bus entered off-state (FATAL)\n"
            "  6. U0100 stored — ECM/PCM completely isolated\n\n"
            "ROOT CAUSE: CAN bus hardware failure — could be shorted CAN-H or CAN-L wire, "
            "damaged terminating resistor, or ECM hardware failure. Water intrusion into "
            "wiring harness is a common cause.\n\n"
            "SEVERITY: CRITICAL\n"
            "SAFE TO DRIVE: NO — multiple safety systems degraded\n\n"
            "ACTION:\n"
            "  1. Do not drive — tow to dealer/specialist\n"
            "  2. Check CAN bus termination resistance (should be 60Ω)\n"
            "  3. Inspect wiring harness for damage/corrosion\n"
            "  4. Test individual ECU communication\n"
            "  5. May require oscilloscope diagnosis of CAN signals\n\n"
            "ESTIMATED COST: $500–$3,000 (wiring repair $200–$800, ECM replacement $1,000–$2,500)"
        ),
    },

    # ── 9. AIRBAG / SRS → B0001 ──────────────────
    {
        "log": (
            "000001 2026/04/14 07:30:00 ECU1 ENGI DIAG INFO System initialization complete\n"
            "000002 2026/04/14 07:30:02 ECU5 ADAS SAFE INFO SRS self-test initiating\n"
            "000003 2026/04/14 07:30:04 ECU5 ADAS SAFE WARN Driver airbag circuit resistance out of range: 4.8Ω (expected: 2.0-3.5Ω)\n"
            "000004 2026/04/14 07:30:05 ECU5 ADAS SAFE ERROR B0001 Driver frontal airbag deployment circuit malfunction\n"
            "000005 2026/04/14 07:30:06 ECU5 ADAS SAFE ERROR SRS module: driver airbag DISABLED\n"
            "000006 2026/04/14 07:30:07 ECU5 ADAS SAFE WARN Clock spring signal intermittent — steering column connector suspect"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify any DTCs",
            "Airbag light is on — what DTCs are in these SRS logs?",
            "Parse this DLT data for airbag fault codes",
            "What's wrong based on these safety system DLT logs?",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — SRS / Airbag System Fault\n\n"
            "IDENTIFIED DTCs:\n"
            "  ⛔ B0001 — Driver Frontal Stage 1 Airbag Deployment Circuit\n"
            "     Source: ECU5 ADAS SAFE (line 4 — explicitly logged)\n"
            "     Evidence: Airbag circuit resistance 4.8Ω (expected 2.0–3.5Ω)\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ⚠️ Driver airbag has been DISABLED by SRS module\n"
            "  ⚠️ Clock spring signal intermittent — likely root cause\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. SRS self-test detected abnormal circuit resistance (4.8Ω vs 2.0–3.5Ω)\n"
            "  2. B0001 stored — driver airbag circuit malfunction\n"
            "  3. SRS module disabled driver airbag (fail-safe to prevent accidental deployment)\n"
            "  4. Clock spring identified as likely fault — intermittent signal\n\n"
            "ROOT CAUSE: Clock spring (spiral cable) in steering column failing. This is the "
            "rotating connector that maintains electrical connection to the steering wheel airbag. "
            "Wear or damage causes resistance to go out of spec.\n\n"
            "SEVERITY: CRITICAL — Airbag will NOT deploy in a crash\n"
            "SAFE TO DRIVE: EXTREME RISK — you have NO driver airbag protection\n\n"
            "ACTION:\n"
            "  1. Understand: your airbag WILL NOT deploy in a crash right now\n"
            "  2. Drive only if absolutely necessary, with extreme caution\n"
            "  3. Schedule repair IMMEDIATELY — this is life-safety\n"
            "  4. Replace clock spring (most likely fix)\n"
            "  5. Dealer repair recommended for SRS system work\n\n"
            "ESTIMATED COST: $300–$800 (clock spring $100–$300, labor $200–$500, SRS reset included)"
        ),
    },

    # ── 10. OXYGEN SENSOR → P0130, P0420 ──────────
    {
        "log": (
            "000001 2026/04/14 13:00:00 ECU1 ENGI DIAG INFO Engine operating normally: RPM=2200 LOAD=45.3%\n"
            "000002 2026/04/14 13:00:30 ECU1 ENGI FUEL WARN O2 sensor Bank 1 Sensor 1 slow response: 320ms (max: 100ms)\n"
            "000003 2026/04/14 13:00:35 ECU1 ENGI FUEL WARN Fuel trim correction unstable: LTFT=+12.5%\n"
            "000004 2026/04/14 13:01:00 ECU1 ENGI FUEL ERROR P0130 O2 Sensor Circuit Malfunction Bank 1 Sensor 1\n"
            "000005 2026/04/14 13:01:10 ECU1 ENGI FUEL WARN Downstream O2 signal mirrors upstream — catalytic efficiency low\n"
            "000006 2026/04/14 13:01:30 ECU1 ENGI DIAG ERROR P0420 Catalyst System Efficiency Below Threshold Bank 1\n"
            "000007 2026/04/14 13:01:35 ECU1 ENGI DIAG ERROR MIL activation: P0130 P0420 stored in fault memory"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify all DTCs",
            "Check engine light on — parse these DLT logs for DTCs",
            "What fault codes are stored from this emissions system log?",
            "DLT shows O2 sensor issues — extract all DTCs and diagnose",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Emissions / Catalytic System Degradation\n\n"
            "IDENTIFIED DTCs:\n"
            "  🟡 P0130 — O2 Sensor Circuit Malfunction (Bank 1 Sensor 1)\n"
            "     Source: ECU1 ENGI FUEL (line 4 — explicitly logged)\n"
            "     Evidence: O2 sensor response 320ms (max 100ms), signal sluggish\n\n"
            "  🟡 P0420 — Catalyst System Efficiency Below Threshold (Bank 1)\n"
            "     Source: ECU1 ENGI DIAG (line 6 — explicitly logged)\n"
            "     Evidence: Downstream O2 signal mirroring upstream — cat not converting\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ⚠️ Long-term fuel trim at +12.5% — ECU compensating for lean condition\n"
            "  ⚠️ Both DTCs confirmed stored in fault memory with MIL active\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Upstream O2 sensor response degraded to 320ms (should be <100ms)\n"
            "  2. Fuel trims became unstable due to poor O2 feedback\n"
            "  3. P0130 stored — O2 sensor circuit malfunction\n"
            "  4. Catalytic converter efficiency dropped (downstream mirrors upstream)\n"
            "  5. P0420 stored — catalyst below threshold\n"
            "  6. MIL activated for both codes\n\n"
            "ROOT CAUSE: The sluggish upstream O2 sensor (P0130) is likely the primary fault. "
            "It caused incorrect fuel mixture, which over time degraded the catalytic converter. "
            "Fix the O2 sensor first, then re-evaluate the cat.\n\n"
            "SEVERITY: MEDIUM\n"
            "SAFE TO DRIVE: YES — no immediate danger, but emissions are high\n\n"
            "ACTION:\n"
            "  1. Replace Bank 1 Sensor 1 (upstream) O2 sensor\n"
            "  2. Clear codes and drive 100+ miles\n"
            "  3. If P0420 returns → catalytic converter needs replacement\n"
            "  4. If P0420 clears → O2 sensor was the root cause\n"
            "  5. Will fail emissions inspection until fixed\n\n"
            "ESTIMATED COST: $150–$2,500 (O2 sensor $100–$300, catalytic converter $500–$2,500)"
        ),
    },

    # ── 11. EGR SYSTEM → P0401 ────────────────────
    {
        "log": (
            "000001 2026/04/14 09:45:00 ECU1 ENGI DIAG INFO System initialization complete\n"
            "000002 2026/04/14 09:45:30 ECU1 ENGI DIAG WARN EGR valve position error: actual 12% vs commanded 35%\n"
            "000003 2026/04/14 09:45:35 ECU1 ENGI DIAG WARN EGR flow test failed: insufficient flow at 2000 RPM\n"
            "000004 2026/04/14 09:45:40 ECU1 ENGI DIAG ERROR P0401 Exhaust Gas Recirculation flow insufficient\n"
            "000005 2026/04/14 09:45:42 ECU1 ENGI IGN WARN Engine knock detected: 3.2° timing retard applied\n"
            "000006 2026/04/14 09:45:45 ECU1 ENGI DIAG ERROR MIL activation: P0401 stored in fault memory"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify DTCs",
            "What fault codes are in this engine log?",
            "Parse DLT messages for diagnostic codes — EGR related",
            "Engine is knocking slightly — here are the ECU logs",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — EGR System Failure\n\n"
            "IDENTIFIED DTCs:\n"
            "  🟡 P0401 — Exhaust Gas Recirculation Flow Insufficient\n"
            "     Source: ECU1 ENGI DIAG (line 4 — explicitly logged)\n"
            "     Evidence: EGR valve stuck — actual 12% vs commanded 35%, flow test failed\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ⚠️ Engine knock detected with 3.2° timing retard — caused by insufficient EGR\n"
            "  ⚠️ MIL activated, P0401 stored in fault memory\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. EGR valve not reaching commanded position (12% vs 35%)\n"
            "  2. EGR flow test failed at 2000 RPM — insufficient exhaust recirculation\n"
            "  3. P0401 stored — EGR flow below threshold\n"
            "  4. Without EGR, combustion temperatures rise → engine knock\n"
            "  5. ECU retarded timing 3.2° to compensate (reduces power)\n\n"
            "ROOT CAUSE: EGR valve stuck partially closed — carbon buildup is the most common cause. "
            "The valve passages are clogged, preventing flow even when ECU commands it open.\n\n"
            "SEVERITY: MEDIUM\n"
            "SAFE TO DRIVE: YES — slight power reduction but no immediate danger\n\n"
            "ACTION:\n"
            "  1. Clean EGR valve and passages (may resolve issue)\n"
            "  2. If cleaning fails, replace EGR valve\n"
            "  3. Check EGR vacuum lines for leaks\n"
            "  4. Will fail emissions test until fixed\n\n"
            "ESTIMATED COST: $100–$500 (EGR cleaning $100–$200, valve replacement $200–$500)"
        ),
    },

    # ── 12. EVAP SYSTEM → P0442 ───────────────────
    {
        "log": (
            "000001 2026/04/14 06:00:00 ECU1 ENGI DIAG INFO Cold start initialization\n"
            "000002 2026/04/14 06:00:30 ECU1 ENGI DIAG INFO EVAP system leak test initiating\n"
            "000003 2026/04/14 06:01:00 ECU1 ENGI FUEL WARN EVAP system pressure decay: 2.1 inH2O/min (max: 0.5)\n"
            "000004 2026/04/14 06:01:10 ECU1 ENGI FUEL WARN EVAP purge valve activation: pressure still decaying\n"
            "000005 2026/04/14 06:01:30 ECU1 ENGI FUEL ERROR P0442 EVAP system small leak detected\n"
            "000006 2026/04/14 06:01:35 ECU1 ENGI DIAG INFO MIL pending: P0442 — will confirm on next drive cycle"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify DTCs",
            "Check engine light came on after refueling — what do these DLT logs show?",
            "What fault codes are in this EVAP system log?",
            "Parse these DLT messages for diagnostic trouble codes",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — EVAP System Leak\n\n"
            "IDENTIFIED DTCs:\n"
            "  🟢 P0442 — Evaporative Emission Control System Small Leak\n"
            "     Source: ECU1 ENGI FUEL (line 5 — explicitly logged)\n"
            "     Evidence: Pressure decay 2.1 inH2O/min (max 0.5) during EVAP leak test\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ℹ️ Code is currently PENDING — will confirm on next drive cycle\n"
            "  ℹ️ Purge valve activation did not stop the leak\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Cold start triggered EVAP leak test (standard OBD-II monitor)\n"
            "  2. Pressure decayed at 2.1 inH2O/min (4x above 0.5 limit)\n"
            "  3. Purge valve activated — pressure still decaying (leak confirmed)\n"
            "  4. P0442 stored as pending — awaiting second drive cycle confirmation\n\n"
            "ROOT CAUSE (ranked by probability):\n"
            "  1. Loose or cracked gas cap (60%) — most common cause\n"
            "  2. Small crack in EVAP hose or connector (20%)\n"
            "  3. Faulty purge solenoid valve (15%)\n"
            "  4. Cracked charcoal canister (5%)\n\n"
            "SEVERITY: LOW\n"
            "SAFE TO DRIVE: YES — no drivability or safety impact\n\n"
            "ACTION:\n"
            "  1. Remove gas cap, inspect seal, reinstall firmly (click 3+ times)\n"
            "  2. Drive normally for 2-3 days — code may clear itself\n"
            "  3. If light returns → have EVAP smoke test performed\n"
            "  4. Will fail emissions test if code is confirmed\n\n"
            "ESTIMATED COST: $0–$300 (gas cap $10–$20, EVAP repair $100–$300)"
        ),
    },

    # ── 13. IDLE CONTROL → P0507 ──────────────────
    {
        "log": (
            "000001 2026/04/14 17:00:00 ECU1 ENGI DIAG INFO Engine started: cold idle\n"
            "000002 2026/04/14 17:00:15 ECU1 ENGI DIAG WARN Idle speed high: 1250 RPM (target: 750 RPM)\n"
            "000003 2026/04/14 17:00:20 ECU1 ENGI DIAG WARN IAC valve correction at maximum: cannot reduce idle\n"
            "000004 2026/04/14 17:00:30 ECU1 ENGI FUEL WARN Throttle position at idle: 8.5% (expected: 0-2%)\n"
            "000005 2026/04/14 17:00:40 ECU1 ENGI DIAG ERROR P0507 Idle Air Control System RPM Higher Than Expected\n"
            "000006 2026/04/14 17:00:45 ECU1 ENGI DIAG ERROR MIL activation: P0507 stored"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify DTCs",
            "Engine idling too high — what DTCs are in these logs?",
            "Parse these ECU diagnostic logs for fault codes",
            "Car revving high at idle. DLT logs — what's wrong?",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — High Idle Condition\n\n"
            "IDENTIFIED DTCs:\n"
            "  🟡 P0507 — Idle Air Control System RPM Higher Than Expected\n"
            "     Source: ECU1 ENGI DIAG (line 5 — explicitly logged)\n"
            "     Evidence: Idle at 1250 RPM vs 750 RPM target, IAC at max correction\n\n"
            "RELATED OBSERVATIONS:\n"
            "  ⚠️ Throttle position at idle is 8.5% (should be 0–2%) — air leak bypassing throttle\n"
            "  ⚠️ IAC valve at maximum correction — ECU cannot reduce idle further\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. Engine started with idle at 1250 RPM (target 750 RPM)\n"
            "  2. IAC valve reached maximum correction trying to reduce idle\n"
            "  3. Throttle position elevated at 8.5% — indicates unmetered air entering\n"
            "  4. P0507 stored — idle speed uncontrollable\n\n"
            "ROOT CAUSE: Vacuum leak or dirty throttle body. Unmetered air enters past the throttle "
            "plate, raising idle. IAC cannot compensate because it's already at max correction.\n\n"
            "SEVERITY: MEDIUM\n"
            "SAFE TO DRIVE: YES — annoying but not dangerous\n\n"
            "ACTION:\n"
            "  1. Check for vacuum leaks (listen for hissing near intake)\n"
            "  2. Clean throttle body with throttle body cleaner\n"
            "  3. Inspect IAC valve and clean or replace\n"
            "  4. Check PCV valve and hoses\n\n"
            "ESTIMATED COST: $50–$300 (throttle body cleaning $50–$100, IAC valve $75–$250)"
        ),
    },

    # ── 14. MIXED: MISFIRE + LEAN → P0300, P0171 ──
    {
        "log": (
            "000001 2026/04/14 14:00:00 ECU1 ENGI DIAG INFO Engine operating: RPM=850 LOAD=22%\n"
            "000002 2026/04/14 14:00:10 ECU1 ENGI FUEL WARN Short-term fuel trim Bank 1: +22.3% (max: ±25%)\n"
            "000003 2026/04/14 14:00:15 ECU1 ENGI FUEL WARN Long-term fuel trim Bank 1: +15.8% (learning limit approaching)\n"
            "000004 2026/04/14 14:00:25 ECU1 ENGI FUEL ERROR P0171 System Too Lean Bank 1\n"
            "000005 2026/04/14 14:00:30 ECU1 ENGI IGN WARN Misfire count increasing: Cyl 1=8 Cyl 3=6 Cyl 2=5 Cyl 4=4\n"
            "000006 2026/04/14 14:00:40 ECU1 ENGI IGN ERROR P0300 Random/Multiple Cylinder Misfire Detected\n"
            "000007 2026/04/14 14:00:45 ECU1 ENGI DIAG ERROR MIL FLASHING: P0300 P0171 — catalytic converter damage risk"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify all DTCs",
            "Engine running rough with flashing check engine light — parse these DLT logs",
            "What DTCs are stored? DLT shows misfires and lean condition",
            "Multiple DTCs in engine log — extract and diagnose all fault codes",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Lean Condition Causing Multiple Misfires\n\n"
            "IDENTIFIED DTCs:\n"
            "  🟡 P0171 — System Too Lean Bank 1\n"
            "     Source: ECU1 ENGI FUEL (line 4 — explicitly logged)\n"
            "     Evidence: STFT +22.3%, LTFT +15.8% — severe lean condition\n\n"
            "  🔴 P0300 — Random/Multiple Cylinder Misfire Detected\n"
            "     Source: ECU1 ENGI IGN (line 6 — explicitly logged)\n"
            "     Evidence: Misfires across all 4 cylinders (Cyl1=8, Cyl3=6, Cyl2=5, Cyl4=4)\n\n"
            "CRITICAL WARNING:\n"
            "  ⛔ MIL is FLASHING — this indicates active misfire severe enough to damage catalytic converter\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. STFT reached +22.3% — ECU adding significant extra fuel to compensate lean condition\n"
            "  2. LTFT learned +15.8% — chronic lean condition, not transient\n"
            "  3. P0171 stored — fuel system cannot achieve stoichiometric mixture\n"
            "  4. Lean mixture caused misfires across all cylinders\n"
            "  5. P0300 stored — random misfire pattern (not single cylinder)\n"
            "  6. MIL flashing — catalytic converter damage imminent\n\n"
            "ROOT CAUSE: The lean condition (P0171) is the PRIMARY fault causing the misfires (P0300). "
            "When all cylinders misfire randomly, it's a shared resource issue — not individual coil/plug failure.\n\n"
            "Most likely causes:\n"
            "  1. Large vacuum leak (intake manifold gasket, brake booster hose) — 50%\n"
            "  2. Failed MAF sensor (under-reading airflow) — 30%\n"
            "  3. Fuel pump weak (insufficient pressure at idle) — 15%\n"
            "  4. Multiple clogged injectors — 5%\n\n"
            "SEVERITY: HIGH — FLASHING MIL\n"
            "SAFE TO DRIVE: NO — stop driving immediately, catalytic converter damage occurring NOW\n\n"
            "ACTION:\n"
            "  1. Pull over safely and shut off engine\n"
            "  2. Do NOT continue driving with a flashing check engine light\n"
            "  3. Have vehicle towed or carefully driven to nearest mechanic\n"
            "  4. Request vacuum leak test and MAF sensor check first\n"
            "  5. Check fuel pressure at the rail\n\n"
            "ESTIMATED COST: $50–$2,500 (vacuum fix $50–$200, MAF $100–$350, cat if damaged $500–$2,500)"
        ),
    },

    # ── 15. WHEEL BEARING + ABS → C0034 ───────────
    {
        "log": (
            "000001 2026/04/14 11:30:00 ECU2 BRAK ABS INFO ABS self-test passed\n"
            "000002 2026/04/14 11:30:30 ECU2 BRAK ABS WARN Right front wheel speed sensor noise: signal quality 62% (min: 85%)\n"
            "000003 2026/04/14 11:30:45 ECU2 BRAK ABS WARN Right front wheel speed deviation: 8.2% from other wheels\n"
            "000004 2026/04/14 11:31:00 ECU2 BRAK ABS ERROR Right front wheel speed signal intermittent\n"
            "000005 2026/04/14 11:31:05 ECU2 BRAK ABS ERROR C0034 Right front wheel speed sensor circuit failure\n"
            "000006 2026/04/14 11:31:08 ECU2 BRAK STAB WARN Vehicle stability control partially disabled"
        ),
        "question_variants": [
            "Analyze these DLT logs and identify DTCs",
            "ABS and stability control lights on — what DTCs are in these logs?",
            "Parse brake ECU DLT logs for fault codes",
            "What's wrong with my brakes based on these DLT messages?",
        ],
        "analysis": (
            "DLT LOG ANALYSIS — Right Front Wheel Speed Sensor Failure\n\n"
            "IDENTIFIED DTCs:\n"
            "  🔴 C0034 — Right Front Wheel Speed Sensor Circuit\n"
            "     Source: ECU2 BRAK ABS (line 5 — explicitly logged)\n"
            "     Evidence: Signal quality 62% (min 85%), 8.2% speed deviation, intermittent signal\n\n"
            "RELATED SYSTEM IMPACTS:\n"
            "  ⚠️ Vehicle stability control partially disabled\n"
            "  ⚠️ ABS may not function correctly on right front wheel\n\n"
            "FAILURE SEQUENCE:\n"
            "  1. ABS self-test initially passed (sensor was marginal)\n"
            "  2. During driving, signal quality dropped to 62% (below 85% threshold)\n"
            "  3. Speed readings deviated 8.2% from other wheels\n"
            "  4. Signal became intermittent → C0034 stored\n"
            "  5. Stability control partially disabled\n\n"
            "ROOT CAUSE: Right front wheel speed sensor failing — likely due to worn wheel bearing "
            "increasing air gap, corroded sensor connector, or damaged tone ring. The progressive "
            "degradation pattern (noisy → deviated → intermittent) suggests physical wear.\n\n"
            "SEVERITY: HIGH — Safety systems compromised\n"
            "SAFE TO DRIVE: YES, with caution — avoid hard braking and slippery conditions\n\n"
            "ACTION:\n"
            "  1. Inspect right front wheel bearing for play/noise\n"
            "  2. Check sensor connector for corrosion\n"
            "  3. Inspect tone ring for damage or debris\n"
            "  4. Replace sensor and/or wheel bearing\n\n"
            "ESTIMATED COST: $150–$500 (sensor $50–$150, wheel bearing $200–$400 if needed)"
        ),
    },
]


# ─────────────────────────────────────────────────
# ADDITIONAL DLT QUESTION VARIANTS (AUGMENTATION)
# ─────────────────────────────────────────────────

DLT_GENERIC_QUESTIONS = [
    "Analyze these DLT logs and identify any DTCs stored",
    "What diagnostic trouble codes are indicated by these ECU logs?",
    "Review this DLT log data and list all fault codes with analysis",
    "Parse these DLT messages and identify stored DTCs",
    "What fault codes should I expect from these DLT logs?",
    "Identify all DTCs and provide root cause analysis from these logs",
    "Here are my vehicle's DLT logs — what DTCs are present and what do they mean?",
    "Analyze the following ECU diagnostic log trace for fault codes",
]
