"""
simulation/dlt_generator.py
Generate realistic DLT log files for testing.
No ECU hardware required.
"""

import random
import json
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class DLTEntry:
    """Single DLT log entry"""
    timestamp:  str
    ecu_id:     str
    app_id:     str
    context_id: str
    log_level:  str
    payload:    str
    dtcs:       List[str] = None

    def to_text_line(self, index: int) -> str:
        """Format as DLT Viewer text export"""
        return (
            f"{index:06d} "
            f"{self.timestamp} "
            f"{self.ecu_id} "
            f"{self.app_id} "
            f"{self.context_id} "
            f"{self.log_level} "
            f"{self.payload}"
        )

    def to_dict(self) -> dict:
        return {
            "timestamp":  self.timestamp,
            "ecu_id":     self.ecu_id,
            "app_id":     self.app_id,
            "context_id": self.context_id,
            "log_level":  self.log_level,
            "payload":    self.payload,
            "dtcs":       self.dtcs or []
        }


# ── ECU DEFINITIONS ──────────────────────────────

ECU_APPS = {
    "ECU1": {
        "ENGI": {
            "DIAG": "Engine diagnostics",
            "FUEL": "Fuel system",
            "COOL": "Cooling system",
            "IGN":  "Ignition system"
        }
    },
    "ECU2": {
        "BRAK": {
            "ABS":  "Anti-lock braking",
            "STAB": "Stability control",
            "PRES": "Brake pressure"
        }
    },
    "ECU3": {
        "TRNS": {
            "SHFT": "Gear shifting",
            "TORQ": "Torque converter",
            "TEMP": "Trans temperature"
        }
    },
    "ECU4": {
        "BATT": {
            "CHRG": "Charging system",
            "VOLT": "Voltage monitor",
            "CURR": "Current monitor"
        }
    },
    "ECU5": {
        "ADAS": {
            "SENS": "Sensors",
            "CTRL": "Control",
            "SAFE": "Safety monitor"
        }
    }
}

# ── MESSAGE TEMPLATES ─────────────────────────────

NORMAL_MESSAGES = [
    "System initialization complete",
    "Self-test passed: all checks OK",
    "Operating within normal parameters",
    "Sensor calibration verified",
    "CAN bus communication established",
    "ECU handshake successful",
    "Watchdog timer reset",
    "Memory check: OK",
    "Temperature within limits",
    "Voltage level nominal"
]

WARNING_MESSAGES = [
    "Parameter approaching threshold: {param} = {value}{unit}",
    "Sensor reading outside expected range: {param}",
    "Response time degraded: {component} {value}ms",
    "Retry attempt {n} for component {component}",
    "Buffer utilization high: {value}%",
    "Communication timeout: retry scheduled",
    "Calibration drift detected: {param} offset {value}"
]

ERROR_MESSAGES = [
    "{component} signal lost: last value {value}{unit}",
    "Threshold exceeded: {param} = {value}{unit} (max: {max}{unit})",
    "Communication failure: {component} not responding",
    "Checksum mismatch: {component} data corrupted",
    "Injector response time exceeded: {value}ms (max: 5.0ms)",
    "Wheel speed sensor erratic: variance {value}%",
    "Pressure below minimum: {param} = {value}{unit}"
]

FATAL_MESSAGES = [
    "CRITICAL: {component} failure - system shutdown initiated",
    "Heap overflow detected at 0x{addr:04X}",
    "{param} exceeded critical limit: {value}{unit}",
    "Watchdog timeout: {component} not responding",
    "Memory corruption detected: {component}",
    "CAN bus off-state: communication failure",
    "Safety monitor triggered: {reason}"
]

# ── SCENARIO-SPECIFIC LOG TEMPLATES ──────────────

SCENARIO_LOGS = {

    "normal": {
        "messages": [
            ("ECU1", "ENGI", "DIAG", "INFO",
             "Engine operating normally: RPM={rpm:.0f} LOAD={load:.1f}%"),
            ("ECU2", "BRAK", "ABS", "INFO",
             "ABS self-test passed: all wheel sensors OK"),
            ("ECU4", "BATT", "VOLT", "INFO",
             "Battery voltage nominal: {voltage:.2f}V"),
        ]
    },

    "overheating": {
        "messages": [
            ("ECU1", "ENGI", "COOL", "WARN",
             "Coolant temperature rising: {temp:.1f}°C (threshold: 100°C)"),
            ("ECU1", "ENGI", "COOL", "WARN",
             "Coolant temperature high: {temp:.1f}°C"),
            ("ECU1", "ENGI", "COOL", "ERROR",
             "Coolant temperature critical: {temp:.1f}°C (max: 110°C)"),
            ("ECU1", "ENGI", "DIAG", "ERROR",
             "Oil pressure low: {oil:.1f}PSI (min: 25PSI)"),
            ("ECU1", "ENGI", "COOL", "FATAL",
             "Engine overtemp! Coolant: {temp:.1f}°C - emergency shutdown risk")
        ]
    },

    "misfire": {
        "messages": [
            ("ECU1", "ENGI", "IGN", "WARN",
             "Misfire detected: Cylinder 1 count=12"),
            ("ECU1", "ENGI", "IGN", "WARN",
             "Misfire detected: Cylinder 1 count=28"),
            ("ECU1", "ENGI", "IGN", "ERROR",
             "P0301 Cylinder 1 misfire exceeded threshold: count=47"),
            ("ECU1", "ENGI", "FUEL", "WARN",
             "Fuel trim high: STFT=+{stft:.1f}% compensating misfire"),
            ("ECU1", "ENGI", "DIAG", "ERROR",
             "MIL activation: P0301 stored in fault memory")
        ]
    },

    "fuel_failure": {
        "messages": [
            ("ECU1", "ENGI", "FUEL", "WARN",
             "Fuel pressure below threshold: 280kPa (min: 300kPa)"),
            ("ECU1", "ENGI", "FUEL", "ERROR",
             "Injector 1 response time exceeded: 8.2ms (max: 5.0ms)"),
            ("ECU1", "ENGI", "FUEL", "ERROR",
             "Injector 2 response time exceeded: 7.8ms (max: 5.0ms)"),
            ("ECU1", "ENGI", "DIAG", "WARN",
             "Multiple injector faults — entering limp mode"),
            ("ECU1", "ENGI", "FUEL", "FATAL",
             "Fuel rail pressure critical: 220kPa — fuel pump failure suspected")
        ]
    },

    "abs_failure": {
        "messages": [
            ("ECU2", "BRAK", "ABS", "WARN",
             "Left rear wheel speed sensor erratic: variance 45%"),
            ("ECU2", "BRAK", "ABS", "ERROR",
             "Left rear wheel speed signal lost"),
            ("ECU2", "BRAK", "ABS", "ERROR",
             "C0035 Left rear wheel speed sensor circuit failure"),
            ("ECU2", "BRAK", "ABS", "ERROR",
             "ABS control unit: disabling channel 3"),
            ("ECU2", "BRAK", "STAB", "WARN",
             "ESC traction control degraded — reduced capability")
        ]
    },

    "battery_failure": {
        "messages": [
            ("ECU4", "BATT", "VOLT", "WARN",
             "Battery voltage dropping: 12.8V (normal: >13.5V)"),
            ("ECU4", "BATT", "CHRG", "WARN",
             "Alternator output low: 12.2V (expected: 13.8-14.8V)"),
            ("ECU4", "BATT", "VOLT", "ERROR",
             "P0562 System voltage low: 11.6V"),
            ("ECU4", "BATT", "CURR", "ERROR",
             "Charging current zero: alternator not charging"),
            ("ECU4", "BATT", "CHRG", "FATAL",
             "Critical voltage: 11.2V — electrical system failure imminent")
        ]
    },

    "transmission": {
        "messages": [
            ("ECU3", "TRNS", "SHFT", "WARN",
             "Gear shift response delayed: 450ms (normal: <200ms)"),
            ("ECU3", "TRNS", "TORQ", "WARN",
             "Torque converter slip detected: {slip:.1f}%"),
            ("ECU3", "TRNS", "TEMP", "ERROR",
             "Transmission fluid temperature high: 138°C (max: 120°C)"),
            ("ECU3", "TRNS", "SHFT", "ERROR",
             "P0741 Torque converter clutch circuit performance"),
            ("ECU3", "TRNS", "SHFT", "FATAL",
             "P0700 Transmission control system malfunction — limp mode")
        ]
    },

    "multi_fault": {
        "messages": [
            ("ECU1", "ENGI", "COOL", "ERROR",
             "Coolant temp critical: 112°C"),
            ("ECU1", "ENGI", "DIAG", "ERROR",
             "Oil pressure critical: 15PSI"),
            ("ECU4", "BATT", "VOLT", "ERROR",
             "System voltage low: 11.9V"),
            ("ECU1", "ENGI", "COOL", "FATAL",
             "Engine overtemp AND low oil pressure: emergency stop required"),
            ("ECU4", "BATT", "CHRG", "FATAL",
             "Charging system failure concurrent with engine faults"),
            ("ECU1", "ENGI", "DIAG", "FATAL",
             "Multiple critical faults: U0100 ECM communication lost")
        ]
    }
}


class DLTGenerator:
    """
    Generate realistic DLT log files for testing.
    Creates both text and JSON format logs.
    """

    def __init__(self, output_dir: str = "./logs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ── FILE GENERATORS ───────────────────────────

    def generate_normal_log(self,
                             duration_minutes: int = 10,
                             output_file: str = None
                             ) -> str:
        """Generate normal operation DLT log"""
        filename = output_file or (
            f"{self.output_dir}/normal_operation.txt"
        )
        entries  = self._build_normal_entries(
            duration_minutes
        )
        self._write_text_log(entries, filename)
        print(
            f"✅ Normal log: {filename} "
            f"({len(entries)} entries)"
        )
        return filename

    def generate_fault_log(self,
                            scenario: str = "overheating",
                            output_file: str = None
                            ) -> str:
        """Generate fault scenario DLT log"""
        filename = output_file or (
            f"{self.output_dir}/{scenario}_fault.txt"
        )
        entries  = self._build_fault_entries(scenario)
        self._write_text_log(entries, filename)
        print(
            f"✅ Fault log [{scenario}]: {filename} "
            f"({len(entries)} entries)"
        )
        return filename

    def generate_complex_log(self,
                              output_file: str = None
                              ) -> str:
        """
        Generate complex log with multiple scenarios.
        Most realistic for testing full analysis.
        """
        filename = output_file or (
            f"{self.output_dir}/complex_vehicle.txt"
        )

        all_entries = []
        start_time  = datetime.now()
        current_time = start_time

        # Phase 1: Normal startup (5 min)
        entries = self._build_normal_entries(5, current_time)
        all_entries.extend(entries)
        current_time += timedelta(minutes=5)

        # Phase 2: Gradual overheating (3 min)
        entries = self._build_fault_entries(
            "overheating", current_time
        )
        all_entries.extend(entries)
        current_time += timedelta(minutes=3)

        # Phase 3: Fuel system issue (2 min)
        entries = self._build_fault_entries(
            "fuel_failure", current_time
        )
        all_entries.extend(entries)
        current_time += timedelta(minutes=2)

        # Phase 4: Recovery (2 min)
        entries = self._build_normal_entries(2, current_time)
        all_entries.extend(entries)

        self._write_text_log(all_entries, filename)
        print(
            f"✅ Complex log: {filename} "
            f"({len(all_entries)} entries, "
            f"multiple scenarios)"
        )
        return filename

    def generate_all_scenarios(self) -> List[str]:
        """Generate log file for every scenario"""
        files = []

        # Normal operation
        files.append(self.generate_normal_log(5))

        # Each fault scenario
        for scenario_key in SCENARIO_LOGS.keys():
            if scenario_key == "normal":
                continue
            files.append(
                self.generate_fault_log(scenario_key)
            )

        # Complex multi-scenario
        files.append(self.generate_complex_log())

        print(f"\n✅ Generated {len(files)} log files")
        return files

    # ── ENTRY BUILDERS ────────────────────────────

    def _build_normal_entries(self,
                               duration_minutes: int,
                               start_time: datetime = None
                               ) -> List[DLTEntry]:
        """Build normal operation log entries"""
        entries      = []
        current_time = start_time or datetime.now()

        # Startup messages
        startup = [
            ("ECU1", "ENGI", "DIAG", "INFO",
             "Engine ECU initialization complete"),
            ("ECU2", "BRAK", "ABS", "INFO",
             "ABS module ready"),
            ("ECU4", "BATT", "VOLT", "INFO",
             "Battery voltage: 14.1V — OK"),
            ("ECU3", "TRNS", "SHFT", "INFO",
             "Transmission control unit ready"),
            ("ECU5", "ADAS", "SAFE", "INFO",
             "Safety monitor initialized"),
        ]

        for ecu, app, ctx, level, msg in startup:
            entries.append(DLTEntry(
                timestamp=current_time.strftime(
                    "%Y/%m/%d %H:%M:%S.000000"
                ),
                ecu_id=ecu, app_id=app,
                context_id=ctx, log_level=level,
                payload=msg
            ))
            current_time += timedelta(seconds=1)

        # Regular operation messages
        interval = timedelta(seconds=2)
        end_time = (start_time or datetime.now()) + \
                   timedelta(minutes=duration_minutes)

        while current_time < end_time:
            # Mix of INFO messages
            template = random.choice(
                SCENARIO_LOGS["normal"]["messages"]
            )
            ecu, app, ctx, level, msg_tpl = template
            msg = msg_tpl.format(
                rpm=random.uniform(1800, 2400),
                load=random.uniform(30, 50),
                voltage=random.uniform(13.8, 14.4)
            )

            entries.append(DLTEntry(
                timestamp=current_time.strftime(
                    "%Y/%m/%d %H:%M:%S.%f"
                )[:26],
                ecu_id=ecu, app_id=app,
                context_id=ctx, log_level=level,
                payload=msg
            ))

            # Occasional INFO from other ECUs
            if random.random() < 0.3:
                entries.append(DLTEntry(
                    timestamp=current_time.strftime(
                        "%Y/%m/%d %H:%M:%S.%f"
                    )[:26],
                    ecu_id="ECU2",
                    app_id="BRAK",
                    context_id="ABS",
                    log_level="INFO",
                    payload=random.choice(NORMAL_MESSAGES)
                ))

            current_time += interval

        return entries

    def _build_fault_entries(self,
                               scenario: str,
                               start_time: datetime = None
                               ) -> List[DLTEntry]:
        """Build fault scenario log entries"""
        entries      = []
        current_time = start_time or datetime.now()
        templates    = SCENARIO_LOGS.get(
            scenario, SCENARIO_LOGS["normal"]
        )["messages"]

        # Add some normal entries first
        for _ in range(random.randint(5, 10)):
            entries.append(DLTEntry(
                timestamp=current_time.strftime(
                    "%Y/%m/%d %H:%M:%S.%f"
                )[:26],
                ecu_id="ECU1",
                app_id="ENGI",
                context_id="DIAG",
                log_level="INFO",
                payload=random.choice(NORMAL_MESSAGES)
            ))
            current_time += timedelta(
                seconds=random.uniform(1, 3)
            )

        # Add fault-specific messages
        for ecu, app, ctx, level, msg_tpl in templates:
            # Format message with realistic values
            msg = self._format_message(msg_tpl)

            # Extract DTCs if in message
            import re
            dtcs = re.findall(
                r'\b[PBCU][0-9]{4}\b', msg
            )

            entries.append(DLTEntry(
                timestamp=current_time.strftime(
                    "%Y/%m/%d %H:%M:%S.%f"
                )[:26],
                ecu_id=ecu, app_id=app,
                context_id=ctx, log_level=level,
                payload=msg,
                dtcs=dtcs
            ))

            current_time += timedelta(
                seconds=random.uniform(0.5, 2.0)
            )

        return entries

    def _format_message(self, template: str) -> str:
        """Fill template with realistic values"""
        try:
            return template.format(
                temp=random.uniform(100, 120),
                oil=random.uniform(10, 22),
                voltage=random.uniform(11.0, 12.5),
                rpm=random.uniform(800, 3500),
                load=random.uniform(60, 90),
                stft=random.uniform(10, 20),
                slip=random.uniform(5, 15),
                n=random.randint(1, 5),
                addr=random.randint(0x1000, 0xFFFF),
                value=random.uniform(1, 999),
                max=random.uniform(100, 500),
                min=random.uniform(10, 100),
                unit="°C",
                param="coolant_temp",
                component="fuel_pump"
            )
        except Exception:
            return template

    # ── FILE WRITERS ──────────────────────────────

    def _write_text_log(self,
                         entries: List[DLTEntry],
                         filename: str):
        """Write entries as DLT Viewer text format"""
        with open(filename, "w") as f:
            # Header
            f.write(
                "# DLT Simulation Log\n"
                "# Generated by automotive_slm simulation\n"
                f"# Date: {datetime.now().isoformat()}\n"
                "#\n"
                "# Index Timestamp ECU APP CTX Level Payload\n"
                "#\n"
            )
            for i, entry in enumerate(entries):
                f.write(
                    entry.to_text_line(i + 1) + "\n"
                )

    def generate_json_log(self,
                           scenario: str = "overheating",
                           output_file: str = None
                           ) -> str:
        """Generate JSON format log for analysis"""
        filename = output_file or (
            f"{self.output_dir}/{scenario}_log.json"
        )
        entries  = self._build_fault_entries(scenario)

        with open(filename, "w") as f:
            data = [e.to_dict() for e in entries]
            import json
            json.dump(data, f, indent=2)

        print(f"✅ JSON log: {filename}")
        return filename

    # ── SECURITY ATTACK GENERATORS ────────────────

    def generate_injection_attack(self,
                                   output_file: str = None,
                                   base_scenario: str = "normal",
                                   inject_count: int = 5
                                   ) -> str:
        """
        Message Injection Attack simulation.

        Inserts DLT entries from a rogue ECU/App combination that
        would never appear in the normal vehicle communication matrix.
        The injected ECU (ECU_ROGUE) sends IGN-level payloads that
        only ECU1/ENGI should emit — a clear policy violation.
        inject_count=0 produces no injection (for FN testing).
        """
        filename = output_file or (
            f"{self.output_dir}/attack_injection.txt"
        )
        entries  = self._build_normal_entries(1)          # 1 min baseline
        current_time = datetime.now() + timedelta(minutes=1)

        # Rogue ECU starts injecting after baseline phase
        rogue_payloads = [
            "Remote unlock command received: all doors",
            "Ignition override: starting engine remotely",
            "ECU_ROGUE: disabling immobilizer check",
            "Fuel pump relay override: ON",
            "ECU_ROGUE: flashing firmware update initiated",
        ]
        for i, payload in enumerate(rogue_payloads[:max(inject_count, 0)]):
            entries.append(DLTEntry(
                timestamp=(
                    current_time + timedelta(seconds=i * 2)
                ).strftime("%Y/%m/%d %H:%M:%S.%f")[:26],
                ecu_id="ECU_ROGUE",          # unknown ECU
                app_id="ENGI",               # impersonating engine app
                context_id="IGN",
                log_level="FATAL",
                payload=payload,
            ))

        self._write_text_log(entries, filename)
        print(f"✅ Injection attack log: {filename} "
              f"({len(entries)} entries, "
              f"{min(inject_count, len(rogue_payloads))} injected messages)")
        return filename

    def generate_replay_attack(self,
                                output_file: str = None,
                                replays: int = 3
                                ) -> str:
        """
        Replay Attack simulation.

        Captures a normal window of messages, then retransmits the
        exact same sequence multiple times with collapsed timestamps
        (all messages in each replay burst arrive within 10ms of
        each other, making delta_ms_prev_same_key near-zero).
        """
        filename = output_file or (
            f"{self.output_dir}/attack_replay.txt"
        )
        # Capture a representative window
        captured = self._build_normal_entries(1)[:20]
        entries  = list(captured)                          # legitimate first pass
        current_time = datetime.now() + timedelta(seconds=30)

        for r in range(replays):
            # Each replay burst: same sequence, timestamps collapsed
            burst_start = current_time + timedelta(seconds=r * 5)
            for i, orig in enumerate(captured):
                replay_ts = burst_start + timedelta(milliseconds=i * 2)
                entries.append(DLTEntry(
                    timestamp=replay_ts.strftime(
                        "%Y/%m/%d %H:%M:%S.%f"
                    )[:26],
                    ecu_id=orig.ecu_id,
                    app_id=orig.app_id,
                    context_id=orig.context_id,
                    log_level=orig.log_level,
                    payload=orig.payload,
                ))

        self._write_text_log(entries, filename)
        print(f"✅ Replay attack log: {filename} "
              f"({replays} replay bursts of {len(captured)} messages)")
        return filename

    def generate_dos_flood(self,
                            output_file: str = None,
                            count: int = 500,
                            window_ms: int = 200,
                            attacker_ecu: str = "ECU1",
                            attacker_app: str = "ENGI"
                            ) -> str:
        """
        Denial-of-Service / Flood Attack simulation.

        Emits `count` FATAL/ERROR frames from a single ECU:App source
        within `window_ms` milliseconds, saturating the bus and
        triggering the per-source dominance detector.
        """
        filename = output_file or (
            f"{self.output_dir}/attack_dos_flood.txt"
        )
        entries      = self._build_normal_entries(1)      # 1 min baseline
        flood_start  = datetime.now() + timedelta(minutes=1)

        # Flood burst: count messages crammed into window_ms
        interval_us = (window_ms * 1000) / max(count, 1)
        for i in range(count):
            ts = flood_start + timedelta(
                microseconds=i * interval_us
            )
            entries.append(DLTEntry(
                timestamp=ts.strftime(
                    "%Y/%m/%d %H:%M:%S.%f"
                )[:26],
                ecu_id=attacker_ecu,
                app_id=attacker_app,
                context_id="DIAG",
                log_level=random.choice(["FATAL", "ERROR"]),
                payload=(
                    f"DoS flood frame {i}: "
                    f"bus saturation attempt seq={i}"
                ),
            ))

        self._write_text_log(entries, filename)
        print(f"✅ DoS flood log: {filename} "
              f"({count} flood frames in {window_ms}ms from "
              f"{attacker_ecu}:{attacker_app})")
        return filename

    def generate_impersonation_attack(self,
                                       output_file: str = None,
                                       target_key: str = "ECU1:ENGI:DIAG",
                                       warmup_msgs: int = 30,
                                       attacker_interval_ms: int = 100
                                       ) -> str:
        """
        ECU Impersonation Attack simulation (clock-skew method).

        Generates a baseline phase with regular timing for a known
        event_key, then switches to an attacker with a distinctly
        different inter-message interval, simulating an oscillator
        with a different clock rate.

        Crucially, the attacker uses the SAME payload template as the
        legitimate ECU so template_id (and therefore event_key) is
        identical — the IDS must rely purely on timing to distinguish
        the attacker from the legitimate ECU.
        """
        filename = output_file or (
            f"{self.output_dir}/attack_impersonation.txt"
        )
        ecu, app, ctx = target_key.split(":")[:3]
        entries  = []
        ts       = datetime.now()

        # Baseline phase: regular 500ms interval (warmup_msgs messages).
        # Consistent payload => stable template_id => timing stats build up
        # on a single event_key so the detector accumulates statistics.
        for i in range(warmup_msgs):
            entries.append(DLTEntry(
                timestamp=ts.strftime(
                    "%Y/%m/%d %H:%M:%S.%f"
                )[:26],
                ecu_id=ecu, app_id=app,
                context_id=ctx,
                log_level="INFO",
                payload="Heartbeat: system nominal",
            ))
            ts += timedelta(milliseconds=500)

        # Attacker phase: SAME payload template (same event_key!) but
        # different inter-message interval — clock-skew is the only signal.
        for i in range(20):
            entries.append(DLTEntry(
                timestamp=ts.strftime(
                    "%Y/%m/%d %H:%M:%S.%f"
                )[:26],
                ecu_id=ecu, app_id=app,
                context_id=ctx,
                log_level="INFO",
                payload="Heartbeat: system nominal",
            ))
            ts += timedelta(milliseconds=attacker_interval_ms)

        self._write_text_log(entries, filename)
        print(f"✅ Impersonation attack log: {filename} "
              f"({warmup_msgs} legit + 20 attacker messages on "
              f"{target_key}, attacker_interval={attacker_interval_ms}ms)")
        return filename

    def generate_fuzz_entries(self,
                               output_file: str = None,
                               count: int = 50
                               ) -> str:
        """
        Fuzzing Attack simulation.

        Produces malformed DLT-format lines: invalid log levels,
        random binary-like payloads, oversized fields, and garbled
        DTC codes — designed to stress-test parser resilience.
        """
        filename = output_file or (
            f"{self.output_dir}/attack_fuzz.txt"
        )
        entries  = self._build_normal_entries(1)           # baseline
        ts       = datetime.now() + timedelta(minutes=1)

        bad_levels   = ["XFATAL", "SUPERROR", "???", "9999", ""]
        bad_payloads = [
            "\x00\x01\x02\xff\xfe\xfd malformed binary",
            "A" * 4096,                                    # oversized
            "DTC: ZZ999 INVALID CODE XYZ",                 # bad DTC
            "",                                            # empty payload
            "payload with\nnewlines\nembedded",
            "0x" + "FF" * 64,                             # hex blob
            "\t\t\t\t\t\t\t",                              # whitespace only
        ]

        for i in range(count):
            ts_str = (
                ts + timedelta(milliseconds=i * 20)
            ).strftime("%Y/%m/%d %H:%M:%S.%f")[:26]

            if i % 3 == 0:
                # Malformed log level
                entries.append(DLTEntry(
                    timestamp=ts_str,
                    ecu_id="ECU1",
                    app_id="ENGI",
                    context_id="DIAG",
                    log_level=random.choice(bad_levels),
                    payload=f"Fuzz frame {i}",
                ))
            elif i % 3 == 1:
                # Bad payload
                entries.append(DLTEntry(
                    timestamp=ts_str,
                    ecu_id="ECU1",
                    app_id="ENGI",
                    context_id="DIAG",
                    log_level="ERROR",
                    payload=random.choice(bad_payloads),
                ))
            else:
                # Garbled ECU/App IDs
                entries.append(DLTEntry(
                    timestamp=ts_str,
                    ecu_id="EC" + str(random.randint(100, 999)),
                    app_id="???" + str(i),
                    context_id="",
                    log_level="WARN",
                    payload=f"Fuzzer probe {i}",
                ))

        self._write_text_log(entries, filename)
        print(f"✅ Fuzz attack log: {filename} "
              f"({count} malformed entries injected)")
        return filename

    def generate_all_attack_logs(self) -> List[str]:
        """Generate one log file for every attack category."""
        files = [
            self.generate_injection_attack(),
            self.generate_replay_attack(),
            self.generate_dos_flood(),
            self.generate_impersonation_attack(),
            self.generate_fuzz_entries(),
        ]
        print(f"\n✅ Generated {len(files)} attack log files")
        return files
