"""
ingestion/obd_reader.py
OBD-II interface for real-time vehicle data
Supports ELM327 USB/Bluetooth adapters
"""

import time
import random
import logging
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)


@dataclass
class VehicleData:
    """Real-time vehicle sensor snapshot"""
    timestamp:          str
    rpm:                Optional[float] = None
    speed_kmh:          Optional[float] = None
    coolant_temp:       Optional[float] = None
    oil_temp:           Optional[float] = None
    throttle_pct:       Optional[float] = None
    fuel_level_pct:     Optional[float] = None
    battery_voltage:    Optional[float] = None
    maf_gs:             Optional[float] = None
    fuel_trim_st:       Optional[float] = None
    fuel_trim_lt:       Optional[float] = None
    intake_temp:        Optional[float] = None
    engine_load:        Optional[float] = None
    oil_pressure:       Optional[float] = None
    active_dtcs:        List[str] = field(default_factory=list)

    def to_prompt_string(self) -> str:
        """Compact sensor string for LLM context"""
        parts = []
        sensor_map = {
            "RPM":          self.rpm,
            "Speed":        self.speed_kmh,
            "Coolant":      self.coolant_temp,
            "OilPress":     self.oil_pressure,
            "Battery":      self.battery_voltage,
            "Fuel":         self.fuel_level_pct,
            "MAF":          self.maf_gs,
            "STFT":         self.fuel_trim_st,
            "Load":         self.engine_load,
        }
        for name, val in sensor_map.items():
            if val is not None:
                parts.append(f"{name}:{val:.1f}")
        if self.active_dtcs:
            parts.append(f"DTCs:{','.join(self.active_dtcs)}")
        return " | ".join(parts)

    def get_alert_level(self) -> str:
        """Determine overall alert level"""
        from config import cfg
        if self.coolant_temp and self.coolant_temp >= 110:
            return "CRITICAL"
        if self.oil_pressure and self.oil_pressure < 18:
            return "CRITICAL"
        if self.battery_voltage and self.battery_voltage < 11.8:
            return "CRITICAL"
        if self.coolant_temp and self.coolant_temp >= 95:
            return "WARNING"
        if self.battery_voltage and self.battery_voltage < 12.2:
            return "WARNING"
        if self.fuel_level_pct and self.fuel_level_pct < 10:
            return "CRITICAL"
        if self.fuel_level_pct and self.fuel_level_pct < 20:
            return "WARNING"
        if self.active_dtcs:
            return "FAULT"
        return "NORMAL"

    def to_dict(self) -> dict:
        return {
            "timestamp":       self.timestamp,
            "rpm":             self.rpm,
            "speed_kmh":       self.speed_kmh,
            "coolant_temp":    self.coolant_temp,
            "oil_pressure":    self.oil_pressure,
            "battery_voltage": self.battery_voltage,
            "fuel_level_pct":  self.fuel_level_pct,
            "maf_gs":          self.maf_gs,
            "fuel_trim_st":    self.fuel_trim_st,
            "engine_load":     self.engine_load,
            "active_dtcs":     self.active_dtcs,
            "alert_level":     self.get_alert_level()
        }


class OBDReader:
    """
    OBD-II reader supporting ELM327 adapters.
    Falls back to simulation if no adapter found.
    """

    def __init__(self, port: str = None, baudrate: int = None):
        from config import cfg
        self.port        = port or cfg.OBD_PORT
        self.baudrate    = baudrate or cfg.OBD_BAUDRATE
        self.connection  = None
        self.connected   = False
        self.sim_mode    = cfg.SIMULATION_MODE
        self._sim_state  = self._init_sim_state()

    def _init_sim_state(self) -> dict:
        """Initialize simulation state"""
        return {
            "coolant_temp":    88.0,
            "rpm":             2200.0,
            "speed_kmh":       60.0,
            "battery_voltage": 14.1,
            "fuel_level_pct":  72.0,
            "oil_pressure":    44.0,
            "engine_load":     35.0,
            "maf_gs":          12.4,
            "fuel_trim_st":    1.2,
            "scenario":        "normal",
            "tick":            0
        }

    def connect(self) -> bool:
        """Connect to OBD-II adapter"""
        if self.sim_mode:
            logger.info("OBD running in SIMULATION MODE")
            return True

        try:
            import obd
            logger.info(f"Connecting to OBD-II on {self.port}...")
            self.connection = obd.OBD(
                portstr=self.port,
                baudrate=self.baudrate,
                fast=False,
                timeout=10
            )
            if self.connection.is_connected():
                self.connected = True
                logger.info("OBD-II Connected!")
                return True
            else:
                logger.warning("OBD not connected — switching to simulation")
                self.sim_mode = True
                return False
        except Exception as e:
            logger.error(f"OBD connection failed: {e}")
            logger.info("Switching to simulation mode")
            self.sim_mode = True
            return False

    def read_sensors(self) -> VehicleData:
        """Read current sensor values"""
        if self.sim_mode:
            return self._simulate_sensors()
        return self._read_live_sensors()

    def _read_live_sensors(self) -> VehicleData:
        """Read from actual OBD adapter"""
        import obd

        data = VehicleData(
            timestamp=datetime.now().isoformat()
        )

        command_map = {
            "rpm":          obd.commands.RPM,
            "speed_kmh":    obd.commands.SPEED,
            "coolant_temp": obd.commands.COOLANT_TEMP,
            "throttle_pct": obd.commands.THROTTLE_POS,
            "fuel_level_pct": obd.commands.FUEL_LEVEL,
            "maf_gs":       obd.commands.MAF,
            "fuel_trim_st": obd.commands.SHORT_FUEL_TRIM_1,
            "fuel_trim_lt": obd.commands.LONG_FUEL_TRIM_1,
            "intake_temp":  obd.commands.INTAKE_TEMP,
            "engine_load":  obd.commands.ENGINE_LOAD,
        }

        for field_name, cmd in command_map.items():
            try:
                resp = self.connection.query(cmd)
                if not resp.is_null():
                    setattr(data, field_name,
                            float(resp.value.magnitude))
            except Exception:
                pass

        # Read DTCs
        try:
            dtc_resp = self.connection.query(
                obd.commands.GET_DTC
            )
            if not dtc_resp.is_null():
                data.active_dtcs = [
                    str(code)
                    for code, _ in dtc_resp.value
                ]
        except Exception:
            pass

        return data

    def _simulate_sensors(self) -> VehicleData:
        """Generate realistic simulated sensor data"""
        s = self._sim_state
        s["tick"] += 1

        # Cycle through scenarios
        tick = s["tick"]
        if tick < 30:
            s["scenario"] = "normal"
        elif tick < 45:
            s["scenario"] = "warming"
        elif tick < 55:
            s["scenario"] = "overheat_warning"
        elif tick < 62:
            s["scenario"] = "overheat_critical"
        elif tick < 75:
            s["scenario"] = "recovery"
        else:
            s["tick"] = 0
            s["scenario"] = "normal"

        scenario_params = {
            "normal": {
                "coolant_temp":    88.0,
                "rpm":             2200.0,
                "oil_pressure":    44.0,
                "battery_voltage": 14.1,
                "fuel_level_pct":  72.0,
            },
            "warming": {
                "coolant_temp":    96.0,
                "rpm":             2800.0,
                "oil_pressure":    38.0,
                "battery_voltage": 13.9,
                "fuel_level_pct":  68.0,
            },
            "overheat_warning": {
                "coolant_temp":    106.0,
                "rpm":             3200.0,
                "oil_pressure":    22.0,
                "battery_voltage": 13.6,
                "fuel_level_pct":  64.0,
            },
            "overheat_critical": {
                "coolant_temp":    115.0,
                "rpm":             3400.0,
                "oil_pressure":    14.0,
                "battery_voltage": 13.4,
                "fuel_level_pct":  62.0,
            },
            "recovery": {
                "coolant_temp":    92.0,
                "rpm":             800.0,
                "oil_pressure":    38.0,
                "battery_voltage": 14.0,
                "fuel_level_pct":  62.0,
            }
        }

        params = scenario_params.get(s["scenario"],
                                      scenario_params["normal"])

        # Add small random noise
        noise = lambda: random.uniform(-1.5, 1.5)

        return VehicleData(
            timestamp=datetime.now().isoformat(),
            rpm=params["rpm"] + noise() * 50,
            speed_kmh=60.0 + noise() * 5,
            coolant_temp=params["coolant_temp"] + noise(),
            oil_pressure=params["oil_pressure"] + noise(),
            battery_voltage=params["battery_voltage"] + noise() * 0.05,
            fuel_level_pct=params["fuel_level_pct"],
            maf_gs=12.4 + noise(),
            fuel_trim_st=1.2 + noise() * 0.5,
            engine_load=35.0 + noise() * 3,
            active_dtcs=["P0301"] if s["scenario"] == "overheat_critical" else []
        )

    def disconnect(self):
        """Disconnect from OBD"""
        if self.connection and self.connected:
            self.connection.close()
            self.connected = False
            logger.info("OBD disconnected")
