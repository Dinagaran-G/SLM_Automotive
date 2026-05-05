"""
simulation/vehicle_simulator.py
Realistic vehicle sensor simulator.
No OBD-II hardware required.
"""

import time
import random
import math
import logging
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SimScenario:
    """A vehicle simulation scenario"""
    name:           str
    description:    str
    duration_ticks: int
    sensors:        Dict
    dtcs:           List[str]
    alert_level:    str


# ── ALL SIMULATION SCENARIOS ──────────────────────

SCENARIOS = {

    "normal_city": SimScenario(
        name="Normal City Driving",
        description="All systems healthy, city traffic",
        duration_ticks=30,
        sensors={
            "rpm":             1800,
            "speed_kmh":       45,
            "coolant_temp":    88,
            "oil_pressure":    44,
            "battery_voltage": 14.1,
            "fuel_level_pct":  72,
            "maf_gs":          9.8,
            "fuel_trim_st":    1.2,
            "engine_load":     32,
            "throttle_pct":    28
        },
        dtcs=[],
        alert_level="NORMAL"
    ),

    "normal_highway": SimScenario(
        name="Normal Highway Driving",
        description="Cruising at highway speed, all OK",
        duration_ticks=30,
        sensors={
            "rpm":             2400,
            "speed_kmh":       110,
            "coolant_temp":    90,
            "oil_pressure":    46,
            "battery_voltage": 14.2,
            "fuel_level_pct":  65,
            "maf_gs":          15.2,
            "fuel_trim_st":    0.8,
            "engine_load":     45,
            "throttle_pct":    40
        },
        dtcs=[],
        alert_level="NORMAL"
    ),

    "low_fuel": SimScenario(
        name="Low Fuel Warning",
        description="Fuel level critically low",
        duration_ticks=20,
        sensors={
            "rpm":             1800,
            "speed_kmh":       55,
            "coolant_temp":    87,
            "oil_pressure":    44,
            "battery_voltage": 14.0,
            "fuel_level_pct":  8,
            "maf_gs":          9.2,
            "fuel_trim_st":    1.0,
            "engine_load":     30,
            "throttle_pct":    26
        },
        dtcs=[],
        alert_level="WARNING"
    ),

    "overheating_warning": SimScenario(
        name="Engine Overheating Warning",
        description="Coolant temperature rising above normal",
        duration_ticks=25,
        sensors={
            "rpm":             3200,
            "speed_kmh":       80,
            "coolant_temp":    104,
            "oil_pressure":    22,
            "battery_voltage": 13.7,
            "fuel_level_pct":  55,
            "maf_gs":          18.5,
            "fuel_trim_st":    2.1,
            "engine_load":     68,
            "throttle_pct":    55
        },
        dtcs=[],
        alert_level="WARNING"
    ),

    "overheating_critical": SimScenario(
        name="Critical Engine Overheat",
        description="Engine critically overheating - STOP NOW",
        duration_ticks=15,
        sensors={
            "rpm":             3500,
            "speed_kmh":       90,
            "coolant_temp":    116,
            "oil_pressure":    14,
            "battery_voltage": 13.4,
            "fuel_level_pct":  52,
            "maf_gs":          21.0,
            "fuel_trim_st":    2.8,
            "engine_load":     78,
            "throttle_pct":    62
        },
        dtcs=["P0217", "P0301"],
        alert_level="CRITICAL"
    ),

    "battery_failing": SimScenario(
        name="Battery/Alternator Failure",
        description="Charging system failing",
        duration_ticks=20,
        sensors={
            "rpm":             850,
            "speed_kmh":       0,
            "coolant_temp":    86,
            "oil_pressure":    42,
            "battery_voltage": 11.6,
            "fuel_level_pct":  60,
            "maf_gs":          3.2,
            "fuel_trim_st":    0.5,
            "engine_load":     12,
            "throttle_pct":    0
        },
        dtcs=["P0562"],
        alert_level="WARNING"
    ),

    "misfire": SimScenario(
        name="Cylinder Misfire",
        description="Cylinder 1 misfire detected",
        duration_ticks=25,
        sensors={
            "rpm":             900,
            "speed_kmh":       0,
            "coolant_temp":    88,
            "oil_pressure":    43,
            "battery_voltage": 14.0,
            "fuel_level_pct":  68,
            "maf_gs":          4.1,
            "fuel_trim_st":    5.2,
            "engine_load":     18,
            "throttle_pct":    5
        },
        dtcs=["P0301"],
        alert_level="FAULT"
    ),

    "multi_fault": SimScenario(
        name="Multiple System Failures",
        description="Multiple critical faults simultaneously",
        duration_ticks=15,
        sensors={
            "rpm":             3100,
            "speed_kmh":       75,
            "coolant_temp":    112,
            "oil_pressure":    15,
            "battery_voltage": 11.9,
            "fuel_level_pct":  45,
            "maf_gs":          17.0,
            "fuel_trim_st":    8.5,
            "engine_load":     72,
            "throttle_pct":    58
        },
        dtcs=["P0217", "P0562", "U0100"],
        alert_level="CRITICAL"
    ),

    "lean_fuel": SimScenario(
        name="Lean Fuel Mixture",
        description="System running lean - fuel/air issue",
        duration_ticks=25,
        sensors={
            "rpm":             2100,
            "speed_kmh":       60,
            "coolant_temp":    89,
            "oil_pressure":    44,
            "battery_voltage": 14.1,
            "fuel_level_pct":  70,
            "maf_gs":          11.2,
            "fuel_trim_st":    14.8,
            "engine_load":     38,
            "throttle_pct":    32
        },
        dtcs=["P0171"],
        alert_level="FAULT"
    ),

    "abs_fault": SimScenario(
        name="ABS Sensor Failure",
        description="Left rear wheel speed sensor failed",
        duration_ticks=20,
        sensors={
            "rpm":             2200,
            "speed_kmh":       65,
            "coolant_temp":    88,
            "oil_pressure":    44,
            "battery_voltage": 14.1,
            "fuel_level_pct":  71,
            "maf_gs":          12.0,
            "fuel_trim_st":    1.1,
            "engine_load":     34,
            "throttle_pct":    30
        },
        dtcs=["C0031"],
        alert_level="FAULT"
    ),

    "transmission_fault": SimScenario(
        name="Transmission Malfunction",
        description="Transmission control system fault",
        duration_ticks=20,
        sensors={
            "rpm":             2800,
            "speed_kmh":       70,
            "coolant_temp":    91,
            "oil_pressure":    43,
            "battery_voltage": 14.0,
            "fuel_level_pct":  62,
            "maf_gs":          13.5,
            "fuel_trim_st":    1.8,
            "engine_load":     52,
            "throttle_pct":    42
        },
        dtcs=["P0700", "P0741"],
        alert_level="FAULT"
    ),

    "recovery": SimScenario(
        name="Post-Alert Recovery",
        description="Vehicle pulled over, engine idling",
        duration_ticks=20,
        sensors={
            "rpm":             800,
            "speed_kmh":       0,
            "coolant_temp":    94,
            "oil_pressure":    38,
            "battery_voltage": 13.9,
            "fuel_level_pct":  50,
            "maf_gs":          3.0,
            "fuel_trim_st":    0.5,
            "engine_load":     10,
            "throttle_pct":    0
        },
        dtcs=["P0301"],
        alert_level="NORMAL"
    )
}


class VehicleSimulator:
    """
    Simulates a real vehicle with realistic sensor data.
    Cycles through scenarios with smooth transitions.
    No hardware required.
    """

    def __init__(self, scenario_name: str = "normal_city"):
        self.current_scenario = SCENARIOS.get(
            scenario_name,
            SCENARIOS["normal_city"]
        )
        self.tick          = 0
        self.noise_factor  = 0.02   # 2% noise
        self.history       = []
        self._log_file     = "./logs/simulation.log"
        self._init_log()

        logger.info(
            f"Simulator started: "
            f"{self.current_scenario.name}"
        )

    def _init_log(self):
        """Initialize simulation log file"""
        import os
        os.makedirs("./logs", exist_ok=True)
        with open(self._log_file, "w") as f:
            f.write(
                f"# Simulation Log\n"
                f"# Started: {datetime.now().isoformat()}\n\n"
            )

    def set_scenario(self, scenario_name: str) -> bool:
        """Switch to a different scenario"""
        if scenario_name in SCENARIOS:
            self.current_scenario = SCENARIOS[scenario_name]
            self.tick = 0
            logger.info(
                f"Scenario changed: {self.current_scenario.name}"
            )
            return True
        return False

    def read_sensors(self) -> Dict:
        """
        Generate realistic sensor reading.
        Adds noise and smooth variation.
        """
        self.tick += 1
        sc       = self.current_scenario
        base     = sc.sensors.copy()

        # Add realistic noise to each sensor
        noisy = {}
        for key, value in base.items():
            noise     = random.gauss(0, value * self.noise_factor)
            noisy[key] = round(value + noise, 2)

        # Add time-based variation (engine warmup sim)
        time_factor = min(self.tick / 30, 1.0)
        if "coolant_temp" in noisy:
            if noisy["coolant_temp"] < 85:
                noisy["coolant_temp"] = round(
                    60 + (base["coolant_temp"] - 60) * time_factor,
                    2
                )

        # Add RPM oscillation at idle
        if base.get("speed_kmh", 0) == 0:
            rpm_osc = math.sin(self.tick * 0.5) * 30
            noisy["rpm"] = round(base["rpm"] + rpm_osc, 0)

        reading = {
            **noisy,
            "timestamp":   datetime.now().isoformat(),
            "active_dtcs": sc.dtcs,
            "alert_level": sc.alert_level,
            "scenario":    sc.name,
            "tick":        self.tick
        }

        self.history.append(reading)

        # Log to file
        self._log_reading(reading)

        return reading

    def _log_reading(self, reading: Dict):
        """Log sensor reading to file"""
        import json
        with open(self._log_file, "a") as f:
            f.write(json.dumps(reading) + "\n")

    def get_scenario_list(self) -> List[Dict]:
        """Get all available scenarios"""
        return [
            {
                "key":         k,
                "name":        v.name,
                "description": v.description,
                "alert_level": v.alert_level,
                "dtcs":        v.dtcs
            }
            for k, v in SCENARIOS.items()
        ]

    def run_full_cycle(self,
                        tick_delay: float = 0.5) -> List[Dict]:
        """Run through all scenarios automatically"""
        all_readings = []

        print("\n🔄 Running full scenario cycle...\n")

        for scenario_key, scenario in SCENARIOS.items():
            self.set_scenario(scenario_key)
            print(
                f"  📍 Scenario: {scenario.name} "
                f"({scenario.alert_level})"
            )

            for _ in range(min(scenario.duration_ticks, 5)):
                reading = self.read_sensors()
                all_readings.append(reading)
                time.sleep(tick_delay)

        return all_readings

    def inject_fault(self,
                      dtc_code: str,
                      sensor_changes: Dict = None):
        """
        Inject a specific fault condition.
        Useful for targeted testing.
        """
        import copy
        current = copy.deepcopy(self.current_scenario)
        current.dtcs.append(dtc_code)

        if sensor_changes:
            for key, value in sensor_changes.items():
                if key in current.sensors:
                    current.sensors[key] = value

        current.alert_level = "FAULT"
        self.current_scenario = current

        logger.info(
            f"Fault injected: {dtc_code} "
            f"with changes {sensor_changes}"
        )

    @property
    def current_status(self) -> str:
        return self.current_scenario.alert_level

    @property
    def current_dtcs(self) -> List[str]:
        return self.current_scenario.dtcs
