"""
prepare_dataset.py
Build complete automotive fine-tuning dataset
"""

import json
import random
import os
from datasets import Dataset, DatasetDict
from typing import List, Dict
from datetime import datetime

from dataset.dlt_training_data import (
    DLT_DTC_SAMPLES, DLT_GENERIC_QUESTIONS
)
from dataset.automotive_usecases import (
    AUTOMOTIVE_USECASES, detect_language, SUPPORTED_LANGUAGES
)

# ─────────────────────────────────────────────────
# RAW DATA
# ─────────────────────────────────────────────────

DTC_SAMPLES = {
    "P0101": {
        "name": "Mass Air Flow Sensor Range/Performance",
        "system": "Engine", "severity": "MEDIUM",
        "safe_to_drive": True, "cost": "$50-$350",
        "causes": [
            "Dirty MAF sensor",
            "Air intake leak",
            "Faulty MAF sensor",
            "Clogged air filter"
        ],
        "symptoms": [
            "Poor fuel economy",
            "Rough idle",
            "Hesitation during acceleration"
        ]
    },
    "P0171": {
        "name": "System Too Lean Bank 1",
        "system": "Fuel", "severity": "MEDIUM",
        "safe_to_drive": True, "cost": "$50-$400",
        "causes": [
            "Vacuum leak",
            "Dirty MAF sensor",
            "Clogged injectors",
            "Weak fuel pump"
        ],
        "symptoms": [
            "Rough idle",
            "Poor fuel economy",
            "Hesitation"
        ]
    },
    "P0300": {
        "name": "Random/Multiple Cylinder Misfire",
        "system": "Ignition", "severity": "HIGH",
        "safe_to_drive": False, "cost": "$150-$2000",
        "causes": [
            "Worn spark plugs",
            "Faulty coil pack",
            "Low fuel pressure",
            "Engine damage"
        ],
        "symptoms": [
            "Severe engine roughness",
            "Flashing MIL",
            "Loss of power"
        ]
    },
    "P0301": {
        "name": "Cylinder 1 Misfire Detected",
        "system": "Ignition", "severity": "HIGH",
        "safe_to_drive": True, "cost": "$20-$400",
        "causes": [
            "Worn spark plug cyl 1",
            "Bad ignition coil cyl 1",
            "Clogged injector",
            "Low compression"
        ],
        "symptoms": [
            "Rough idle",
            "Engine vibration",
            "Power loss"
        ]
    },
    "P0420": {
        "name": "Catalyst System Efficiency Below Threshold",
        "system": "Emissions", "severity": "MEDIUM",
        "safe_to_drive": True, "cost": "$100-$2500",
        "causes": [
            "Failing catalytic converter",
            "Exhaust leak",
            "Bad O2 sensor"
        ],
        "symptoms": [
            "Reduced fuel efficiency",
            "Rotten egg smell",
            "Failed emissions test"
        ]
    },
    "P0442": {
        "name": "EVAP System Small Leak",
        "system": "EVAP", "severity": "LOW",
        "safe_to_drive": True, "cost": "$20-$300",
        "causes": [
            "Loose gas cap",
            "Cracked EVAP hose",
            "Faulty purge valve"
        ],
        "symptoms": [
            "Fuel smell occasionally",
            "Slightly reduced economy"
        ]
    },
    "P0562": {
        "name": "System Voltage Low",
        "system": "Electrical", "severity": "HIGH",
        "safe_to_drive": False, "cost": "$100-$800",
        "causes": [
            "Failing alternator",
            "Weak battery",
            "Corroded terminals"
        ],
        "symptoms": [
            "Dimming lights",
            "Battery warning light",
            "Difficulty starting"
        ]
    },
    "P0700": {
        "name": "Transmission Control System Malfunction",
        "system": "Transmission", "severity": "HIGH",
        "safe_to_drive": False, "cost": "$200-$3500",
        "causes": [
            "Faulty TCM",
            "Low trans fluid",
            "Internal fault"
        ],
        "symptoms": [
            "Harsh shifting",
            "Limp mode",
            "Slipping gears"
        ]
    },
    "U0100": {
        "name": "Lost Communication With ECM/PCM",
        "system": "Network", "severity": "CRITICAL",
        "safe_to_drive": False, "cost": "$500-$3000",
        "causes": [
            "ECM failure",
            "CAN bus fault",
            "Bad ground"
        ],
        "symptoms": [
            "Multiple warning lights",
            "Systems not responding"
        ]
    },
    "B0001": {
        "name": "Driver Airbag Deployment Control",
        "system": "SRS", "severity": "CRITICAL",
        "safe_to_drive": False, "cost": "$300-$2000",
        "causes": [
            "Faulty airbag module",
            "Clock spring failure",
            "Wiring damage"
        ],
        "symptoms": [
            "Airbag warning light",
            "SRS fault"
        ]
    }
}

SENSOR_SCENARIOS = [
    {
        "sensors": {
            "rpm": 2200, "coolant_temp": 88,
            "oil_pressure": 45, "battery_voltage": 14.1,
            "fuel_level": 72, "speed_kmh": 65
        },
        "status":  "NORMAL",
        "message": "All systems operating normally. Health: Excellent.",
        "action":  "No action required. Continue driving normally."
    },
    {
        "sensors": {
            "rpm": 1800, "coolant_temp": 87,
            "oil_pressure": 44, "battery_voltage": 14.0,
            "fuel_level": 12, "speed_kmh": 55
        },
        "status":  "WARNING",
        "message": "Fuel level critically low at 12%.",
        "action":  "Refuel at nearest gas station immediately."
    },
    {
        "sensors": {
            "rpm": 3200, "coolant_temp": 108,
            "oil_pressure": 22, "battery_voltage": 13.7,
            "fuel_level": 55, "speed_kmh": 80
        },
        "status":  "WARNING",
        "message": "Coolant temperature high at 108°C. Oil pressure low.",
        "action":  "Reduce speed. Turn off AC. If temp rises, pull over."
    },
    {
        "sensors": {
            "rpm": 3500, "coolant_temp": 116,
            "oil_pressure": 14, "battery_voltage": 13.5,
            "fuel_level": 50, "speed_kmh": 90
        },
        "status":  "CRITICAL",
        "message": "CRITICAL: Coolant 116°C! Oil pressure 14 PSI!",
        "action":  "PULL OVER IMMEDIATELY! Shut off engine!"
    },
    {
        "sensors": {
            "rpm": 850, "coolant_temp": 86,
            "oil_pressure": 43, "battery_voltage": 11.6,
            "fuel_level": 60, "speed_kmh": 0
        },
        "status":  "WARNING",
        "message": "Battery voltage critically low at 11.6V.",
        "action":  "Do not turn off engine. Drive to mechanic now."
    },
    {
        "sensors": {
            "rpm": 3100, "coolant_temp": 112,
            "oil_pressure": 15, "battery_voltage": 11.9,
            "fuel_level": 45, "speed_kmh": 75
        },
        "status":  "CRITICAL",
        "message": "MULTIPLE CRITICAL: Overheating + Low oil + Low battery!",
        "action":  "STOP VEHICLE IMMEDIATELY! Multiple critical failures!"
    }
]

MAINTENANCE_QA = [
    {
        "q": "How often should I change my engine oil?",
        "a": (
            "Engine oil change intervals:\n"
            "• Conventional oil: Every 5,000 km or 6 months\n"
            "• Full Synthetic: Every 10,000-15,000 km or 12 months\n"
            "• Synthetic Blend: Every 7,500-10,000 km\n\n"
            "Check your owner's manual for exact specification.\n"
            "Change sooner if oil looks black/gritty on dipstick."
        )
    },
    {
        "q": "How do I know if my battery needs replacement?",
        "a": (
            "Battery replacement signs:\n"
            "• Engine slow to crank when starting\n"
            "• Battery warning light illuminated\n"
            "• Battery age over 3-5 years\n"
            "• Electrical accessories behaving oddly\n"
            "• Voltage below 12.4V when engine off\n\n"
            "Get a free battery test at most auto parts stores."
        )
    },
    {
        "q": "When should I replace my brake pads?",
        "a": (
            "Replace brake pads when:\n"
            "🔴 URGENT:\n"
            "• Grinding metal-on-metal noise when braking\n"
            "• Car pulling to one side\n"
            "• Pedal vibrating during braking\n\n"
            "🟡 SCHEDULE SOON:\n"
            "• Squealing sound when braking\n"
            "• Brake warning light on\n"
            "• Pads visually under 3mm thick\n\n"
            "Cost: $150-$400 per axle. Never delay brake repairs!"
        )
    },
    {
        "q": "Why is my check engine light on?",
        "a": (
            "Check engine light indicates your ECM detected a fault.\n\n"
            "FIRST: Check if it is solid or flashing.\n"
            "• Solid = issue detected, drive carefully\n"
            "• Flashing = SERIOUS, stop driving soon\n\n"
            "QUICK CHECK: If you just refueled, tighten gas cap firmly.\n"
            "Drive 1-2 days, light may reset.\n\n"
            "If light remains: Get FREE OBD scan at AutoZone or O'Reilly.\n"
            "They will read the exact fault code at no charge."
        )
    },
    {
        "q": "What does low tire pressure warning mean?",
        "a": (
            "TPMS (Tire Pressure Monitoring System) warning means\n"
            "one or more tires is 25%+ below recommended pressure.\n\n"
            "Action:\n"
            "1. Check pressure when tires are COLD\n"
            "2. Find recommended PSI on door jamb sticker\n"
            "3. Inflate to correct pressure (typically 30-36 PSI)\n"
            "4. Check all 4 tires plus spare\n\n"
            "Low tire pressure effects:\n"
            "• Reduces fuel economy by 0.5-3%\n"
            "• Increases tire wear\n"
            "• Reduces handling and safety"
        )
    }
]

CONVERSATIONS = [
    {
        "topic": "Brake Grinding Diagnosis",
        "turns": [
            {
                "role": "user",
                "content": "My car makes a strange noise"
            },
            {
                "role": "assistant",
                "content": (
                    "I can help diagnose that. When does the "
                    "noise occur?\n"
                    "a) When braking\n"
                    "b) When turning\n"
                    "c) During acceleration\n"
                    "d) Constantly while driving"
                )
            },
            {
                "role": "user",
                "content": "It happens when I brake, a loud grinding sound"
            },
            {
                "role": "assistant",
                "content": (
                    "Loud grinding during braking is serious.\n"
                    "Two quick questions:\n"
                    "1. Does it grind every time or sometimes?\n"
                    "2. Does the car pull to one side when braking?"
                )
            },
            {
                "role": "user",
                "content": "Every time, and yes it pulls left"
            },
            {
                "role": "assistant",
                "content": (
                    "⚠️ SAFETY ALERT: Metal-on-metal brake contact!\n\n"
                    "DIAGNOSIS: Severely worn brake pads + possible\n"
                    "rotor damage. Pulling = uneven braking.\n\n"
                    "SEVERITY: HIGH - Safety Critical\n\n"
                    "Immediate actions:\n"
                    "✅ Avoid highway driving\n"
                    "✅ Increase following distance\n"
                    "✅ Book service appointment TODAY\n"
                    "❌ Do NOT delay this repair\n\n"
                    "Estimated cost: $300-$650 front axle"
                )
            }
        ]
    },
    {
        "topic": "DLT Error Analysis",
        "turns": [
            {
                "role": "user",
                "content": (
                    "DLT logs show: FATAL heap overflow 0x1234, "
                    "ERROR injection timing fault cylinder 2"
                )
            },
            {
                "role": "assistant",
                "content": (
                    "Analyzing DLT errors from Engine ECU:\n\n"
                    "🚨 FATAL: Heap Overflow at 0x1234\n"
                    "ECM has experienced memory overflow.\n"
                    "Severity: CRITICAL\n"
                    "Impact: ECM software unstable\n\n"
                    "❌ ERROR: Injection Timing Fault - Cylinder 2\n"
                    "Fuel injection timing out of parameters.\n"
                    "Severity: HIGH\n\n"
                    "Are there any DTC codes showing alongside "
                    "these logs? Is the engine running differently?"
                )
            },
            {
                "role": "user",
                "content": "Yes P0302 code, rough idle"
            },
            {
                "role": "assistant",
                "content": (
                    "Complete picture now:\n\n"
                    "ROOT CAUSE ANALYSIS:\n"
                    "P0302 = Cylinder 2 Misfire → confirms DLT fault\n"
                    "ECM memory overflow → injection timing failure\n"
                    "→ Cylinder 2 misfire → rough idle\n\n"
                    "LIKELY SEQUENCE:\n"
                    "ECM overflow → timing error → misfire → rough idle\n\n"
                    "ACTIONS (priority order):\n"
                    "1. Check ECM firmware update from manufacturer\n"
                    "2. Test cylinder 2 fuel injector\n"
                    "3. Inspect injector wiring harness\n"
                    "4. If above OK: ECM replacement required\n\n"
                    "Cost: $150-$200 injector | $800-$1500 ECM\n"
                    "Recommendation: Dealer diagnostic visit"
                )
            }
        ]
    }
]

DLT_SAMPLES = [
    {
        "log": (
            "[14:23:45] ECU1 ENGI DIAG ERROR "
            "Fuel pressure below threshold: 280kPa (min: 300kPa)\n"
            "[14:23:45] ECU1 ENGI FUEL ERROR "
            "Injector 1 response time exceeded: 8.2ms\n"
            "[14:23:46] ECU1 ENGI FUEL FATAL "
            "Fuel rail pressure critical: 220kPa"
        ),
        "q": "Analyze these DLT errors from engine ECU",
        "a": (
            "DIAGNOSIS: Fuel delivery system failure\n\n"
            "SEVERITY: CRITICAL - Vehicle likely in limp mode\n\n"
            "ROOT CAUSE: Progressive fuel pressure loss\n"
            "1. Pressure dropped below min (280kPa vs 300kPa)\n"
            "2. Injectors showing extended response (>5ms limit)\n"
            "3. Pressure reached critical 220kPa (FATAL)\n\n"
            "PROBABLE CAUSE:\n"
            "• Failing fuel pump (65% probability)\n"
            "• Clogged fuel filter (25%)\n"
            "• Failed pressure regulator (10%)\n\n"
            "ACTION:\n"
            "1. Measure fuel pressure at rail\n"
            "2. Test fuel pump flow rate\n"
            "3. Replace fuel filter\n"
            "4. Replace pump if pressure below spec\n\n"
            "COST: $200-$600 pump + filter + labor"
        )
    },
    {
        "log": (
            "[09:15:32] ECU2 BRAK ABS WARN "
            "Left rear wheel speed sensor erratic: 45% variance\n"
            "[09:15:32] ECU2 BRAK ABS ERROR "
            "Left rear wheel speed signal lost\n"
            "[09:15:33] ECU2 BRAK ABS ERROR "
            "C0035 ABS channel 3 disabled\n"
            "[09:15:33] ECU2 BRAK STAB WARN "
            "ESC traction control degraded"
        ),
        "q": "What do these brake system DLT logs indicate?",
        "a": (
            "DIAGNOSIS: Left rear wheel speed sensor failure\n\n"
            "SEVERITY: HIGH - Safety systems compromised\n\n"
            "DTC: C0035 (Left Rear WSS Circuit Failure)\n\n"
            "ROOT CAUSE:\n"
            "Sensor signal became erratic (45% variance)\n"
            "→ Complete signal loss from left rear\n"
            "→ ABS disabled channel 3 (correct fail-safe)\n"
            "→ ESC now operating in degraded mode\n\n"
            "CURRENT STATUS:\n"
            "❌ ABS partially disabled (rear left)\n"
            "❌ ESC/Traction control degraded\n"
            "✅ Normal braking functional\n\n"
            "ACTION:\n"
            "1. Replace left rear wheel speed sensor\n"
            "2. Inspect sensor wiring for corrosion\n"
            "3. Check tone ring on wheel hub\n\n"
            "COST: $150-$400 including labor\n"
            "Drive carefully to mechanic - avoid hard braking"
        )
    }
]


# ─────────────────────────────────────────────────
# DATASET BUILDER
# ─────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are AutoDiag, an expert automotive diagnostic AI. "
    "You analyze OBD-II fault codes, vehicle sensor data, "
    "and DLT (Diagnostic Log and Trace) ECU logs. "
    "For every analysis provide: DIAGNOSIS, SEVERITY "
    "(CRITICAL/HIGH/MEDIUM/LOW), ROOT CAUSE, ACTION, "
    "and COST estimate. When given DLT logs, identify all "
    "stored DTCs, explain the failure sequence, and provide "
    "root cause analysis."
)


def format_phi35(question: str,
                  answer: str,
                  context: str = "") -> str:
    """Format as Phi-3.5 chat template"""
    if context:
        user = f"{question}\n\nDLT Log Data:\n{context}"
    else:
        user = question
    return (
        f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
        f"<|user|>\n{user}<|end|>\n"
        f"<|assistant|>\n{answer}<|end|>"
    )


def format_conversation(turns: list) -> str:
    """Format multi-turn conversation as Phi-3.5 template"""
    text = f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
    for turn in turns:
        if turn["role"] == "user":
            text += f"<|user|>\n{turn['content']}<|end|>\n"
        elif turn["role"] == "assistant":
            text += f"<|assistant|>\n{turn['content']}<|end|>\n"
    return text


def build_dtc_samples() -> List[Dict]:
    samples = []
    templates = [
        "What does fault code {code} mean?",
        "My scanner shows {code}. What is wrong?",
        "Explain OBD code {code}.",
        "I got error {code}. Is it serious?",
        "Can I drive with code {code}?",
        "How much to fix code {code}?",
        "What causes {code}?",
        "{code} appeared on my OBD reader.",
    ]

    for code, info in DTC_SAMPLES.items():
        icon = {
            "CRITICAL": "⛔",
            "HIGH":     "🔴",
            "MEDIUM":   "🟡",
            "LOW":      "🟢"
        }.get(info["severity"], "⚠️")

        causes_text = "\n".join(
            [f"  {i+1}. {c}"
             for i, c in enumerate(info["causes"][:4])]
        )
        symptoms_text = "\n".join(
            [f"  • {s}" for s in info["symptoms"]]
        )
        drive_text = (
            "✅ Safe to drive with caution"
            if info["safe_to_drive"]
            else "❌ Do NOT drive - risk of damage"
        )

        answer = (
            f"{icon} Code {code}: {info['name']}\n"
            f"System: {info['system']}\n"
            f"Severity: {info['severity']}\n\n"
            f"Common Causes:\n{causes_text}\n\n"
            f"Symptoms:\n{symptoms_text}\n\n"
            f"Safe to drive? {drive_text}\n"
            f"Estimated Cost: {info['cost']}"
        )

        for template in templates:
            q = template.format(code=code)
            samples.append({
                "text": format_phi35(q, answer)
            })

    return samples


def build_sensor_samples() -> List[Dict]:
    samples = []

    for sc in SENSOR_SCENARIOS:
        sensor_str = ", ".join(
            [f"{k.replace('_', ' ')}: {v}"
             for k, v in sc["sensors"].items()]
        )
        answer = (
            f"{sc['message']}\n\n"
            f"Status: {sc['status']}\n"
            f"Action: {sc['action']}"
        )

        questions = [
            f"Analyze vehicle sensors: {sensor_str}",
            f"Current readings: {sensor_str}. Any issues?",
            f"Check these values: {sensor_str}",
            f"Vehicle data: {sensor_str}. Status?",
        ]

        for q in questions:
            samples.append({
                "text": format_phi35(q, answer)
            })

    return samples


def build_maintenance_samples() -> List[Dict]:
    samples = []
    for qa in MAINTENANCE_QA:
        samples.append({
            "text": format_phi35(qa["q"], qa["a"])
        })
        variants = [
            f"Can you explain: {qa['q'].lower()}",
            f"I want to know: {qa['q'].lower()}",
            f"Please tell me: {qa['q'].lower()}",
        ]
        for v in variants:
            samples.append({
                "text": format_phi35(v, qa["a"])
            })
    return samples


def build_conversation_samples() -> List[Dict]:
    samples = []
    for conv in CONVERSATIONS:
        text = format_conversation(conv["turns"])
        samples.append({"text": text})
        turns = conv["turns"]
        for i in range(0, len(turns) - 1, 2):
            if (turns[i]["role"] == "user" and
                    i + 1 < len(turns) and
                    turns[i+1]["role"] == "assistant"):
                samples.append({
                    "text": format_phi35(
                        turns[i]["content"],
                        turns[i+1]["content"]
                    )
                })
    return samples


def build_dlt_samples() -> List[Dict]:
    """Build DLT log analysis training samples — original 2 samples"""
    samples = []
    for s in DLT_SAMPLES:
        samples.append({
            "text": format_phi35(
                s["q"], s["a"], context=s["log"]
            )
        })
    return samples


def build_dlt_dtc_samples() -> List[Dict]:
    """Build rich DLT→DTC extraction training samples
    
    Each sample teaches the model to:
    1. Read raw DLT log entries
    2. Identify DTCs (explicit and implied)
    3. Trace the failure sequence
    4. Provide root cause analysis
    5. Recommend action and cost
    """
    samples = []

    for entry in DLT_DTC_SAMPLES:
        log      = entry["log"]
        analysis = entry["analysis"]

        # Use all question variants for each log
        for question in entry["question_variants"]:
            samples.append({
                "text": format_phi35(
                    question, analysis, context=log
                )
            })

        # Also use generic questions for variety
        for gq in random.sample(
            DLT_GENERIC_QUESTIONS,
            min(3, len(DLT_GENERIC_QUESTIONS))
        ):
            samples.append({
                "text": format_phi35(
                    gq, analysis, context=log
                )
            })

    return samples


def build_usecase_samples() -> List[Dict]:
    """Build training samples from 50 automotive use cases (multilingual)"""
    samples = []

    # Language-specific system prompts
    SYS_PROMPTS = {
        "en": SYSTEM_PROMPT,
        "de": (
            "Du bist AutoDiag, ein KFZ-Diagnose-Assistent. "
            "Beantworte alle Fragen auf Deutsch."
        ),
        "fr": (
            "Vous êtes AutoDiag, un assistant diagnostic automobile. "
            "Répondez en français."
        ),
        "es": (
            "Eres AutoDiag, un asistente de diagnóstico automotriz. "
            "Responde en español."
        ),
        "hi": (
            "आप AutoDiag हैं, एक ऑटोमोटिव डायग्नोस्टिक AI। "
            "हिंदी में जवाब दें।"
        ),
        "ja": (
            "あなたはAutoDiag、自動車診断AIアシスタントです。"
            "日本語で回答してください。"
        ),
        "ru": (
            "Вы AutoDiag, автомобильный диагностический ассистент. "
            "Отвечайте на русском языке."
        ),
    }

    for uc in AUTOMOTIVE_USECASES:
        lang = uc.get("lang", "en")
        sys_prompt = SYS_PROMPTS.get(lang, SYSTEM_PROMPT)

        # Build Phi-3.5 formatted sample with language-aware system prompt
        text = (
            f"<|system|>\n{sys_prompt}<|end|>\n"
            f"<|user|>\n{uc['input']}<|end|>\n"
            f"<|assistant|>\n{uc['output']}<|end|>"
        )
        samples.append({"text": text})

    return samples


def main():
    print("=" * 50)
    print("  AUTOMOTIVE DATASET BUILDER")
    print("=" * 50)

    os.makedirs("./dataset", exist_ok=True)

    all_samples = []
    all_samples.extend(build_dtc_samples())
    all_samples.extend(build_sensor_samples())
    all_samples.extend(build_maintenance_samples())
    all_samples.extend(build_conversation_samples())
    all_samples.extend(build_dlt_samples())
    all_samples.extend(build_dlt_dtc_samples())
    all_samples.extend(build_usecase_samples())

    random.seed(42)
    random.shuffle(all_samples)

    total = len(all_samples)
    print(f"\n  Total samples: {total}")
    print(f"    DTC samples      : {len(build_dtc_samples())}")
    print(f"    Sensor samples   : {len(build_sensor_samples())}")
    print(f"    Maintenance      : {len(build_maintenance_samples())}")
    print(f"    Conversation     : {len(build_conversation_samples())}")
    print(f"    DLT (original)   : {len(build_dlt_samples())}")
    print(f"    DLT→DTC (new)    : {len(build_dlt_dtc_samples())}")
    print(f"    Use Cases (50)   : {len(build_usecase_samples())}")
    print(f"  Prompt format: Phi-3.5 (<|system|>/<|user|>/<|assistant|>)")

    dataset = Dataset.from_list(all_samples)
    split1  = dataset.train_test_split(
        test_size=0.2, seed=42
    )
    split2  = split1["test"].train_test_split(
        test_size=0.5, seed=42
    )

    dataset_dict = DatasetDict({
        "train":      split1["train"],
        "validation": split2["train"],
        "test":       split2["test"]
    })

    print(f"  Train   : {len(dataset_dict['train'])}")
    print(f"  Val     : {len(dataset_dict['validation'])}")
    print(f"  Test    : {len(dataset_dict['test'])}")

    dataset_dict.save_to_disk("./dataset")

    for split_name, data in dataset_dict.items():
        path = f"./dataset/{split_name}.jsonl"
        with open(path, "w") as f:
            for sample in data:
                f.write(json.dumps(sample) + "\n")

    print(f"\n✅ Dataset saved to ./dataset/")


if __name__ == "__main__":
    main()
