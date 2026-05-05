"""
ingestion/can_reader.py
CAN Bus reader for raw vehicle network data
"""

import struct
import logging
import threading
from datetime import datetime
from typing import Dict, Optional, Callable
from dataclasses import dataclass, field
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class CANFrame:
    """Single CAN Bus frame"""
    timestamp:  str
    can_id:     int
    length:     int
    data:       bytes
    interface:  str = "can0"
    is_extended: bool = False

    @property
    def can_id_hex(self) -> str:
        return f"0x{self.can_id:04X}"

    @property
    def data_hex(self) -> str:
        return " ".join(f"{b:02X}" for b in self.data)

    def to_dict(self) -> dict:
        return {
            "timestamp":    self.timestamp,
            "can_id":       self.can_id_hex,
            "length":       self.length,
            "data_hex":     self.data_hex,
            "interface":    self.interface
        }


# Standard OBD-II CAN IDs
OBD_REQUEST_ID  = 0x7DF
OBD_RESPONSE_BASE = 0x7E8

# Common CAN IDs for automotive
KNOWN_CAN_IDS = {
    0x0C0: "Engine_RPM",
    0x0D0: "Vehicle_Speed",
    0x130: "Throttle_Position",
    0x140: "Engine_Load",
    0x1A0: "Brake_Status",
    0x220: "Fuel_Level",
    0x3B0: "Battery_Voltage",
    0x3D0: "Coolant_Temperature",
    0x4A0: "Transmission_Status",
    0x5A0: "ABS_Status",
    # Body Control Module (BCM) — actuator commands
    0x2A0: "BCM_Window_Control",
    0x2B0: "BCM_Door_Lock",
    0x2C0: "BCM_Mirror_Control",
    0x2D0: "BCM_Light_Control",
    0x2E0: "BCM_Sunroof_Control",
    0x2F0: "BCM_Trunk_Control",
    0x310: "BCM_Climate_Control",
}


class CANDecoder:
    """Decode raw CAN frames to engineering values"""

    def decode_rpm(self, data: bytes) -> Optional[float]:
        if len(data) >= 2:
            raw = struct.unpack(">H", data[:2])[0]
            return raw * 0.25

    def decode_speed(self, data: bytes) -> Optional[float]:
        if len(data) >= 1:
            return data[0] * 1.0

    def decode_temperature(self, data: bytes) -> Optional[float]:
        if len(data) >= 1:
            return data[0] - 40.0

    def decode_voltage(self, data: bytes) -> Optional[float]:
        if len(data) >= 2:
            raw = struct.unpack(">H", data[:2])[0]
            return raw * 0.001

    def decode_throttle(self, data: bytes) -> Optional[float]:
        if len(data) >= 1:
            return (data[0] / 255.0) * 100.0

    def decode_frame(self, frame: CANFrame) -> Dict:
        """Decode a CAN frame to engineering values"""
        result = {
            "can_id":    frame.can_id_hex,
            "name":      KNOWN_CAN_IDS.get(frame.can_id, "Unknown"),
            "raw_data":  frame.data_hex,
            "timestamp": frame.timestamp
        }

        can_id = frame.can_id
        data   = frame.data

        decoders = {
            0x0C0: ("rpm",           self.decode_rpm),
            0x0D0: ("speed_kmh",     self.decode_speed),
            0x3D0: ("coolant_temp",  self.decode_temperature),
            0x3B0: ("battery_voltage", self.decode_voltage),
            0x130: ("throttle_pct",  self.decode_throttle),
        }

        if can_id in decoders:
            field_name, decoder_fn = decoders[can_id]
            value = decoder_fn(data)
            if value is not None:
                result["value"]      = round(value, 2)
                result["field_name"] = field_name

        return result


class CANReader:
    """
    Read CAN Bus frames from vehicle network.
    Falls back to simulation if interface unavailable.
    """

    def __init__(self, interface: str = "can0",
                 bitrate: int = 500000):
        self.interface   = interface
        self.bitrate     = bitrate
        self.running     = False
        self.decoder     = CANDecoder()
        self.frame_buffer = deque(maxlen=1000)
        self._lock        = threading.Lock()
        self.sim_mode     = False

    def setup_interface(self) -> bool:
        """Setup CAN network interface"""
        import subprocess
        try:
            subprocess.run(
                ["sudo", "ip", "link", "set",
                 self.interface, "up", "type", "can",
                 "bitrate", str(self.bitrate)],
                check=True,
                capture_output=True
            )
            logger.info(
                f"CAN interface {self.interface} ready "
                f"at {self.bitrate}bps"
            )
            return True
        except Exception as e:
            logger.warning(
                f"CAN interface setup failed: {e}. "
                f"Using simulation."
            )
            self.sim_mode = True
            return False

    def start_reading(self,
                       callback: Optional[Callable] = None):
        """Start CAN frame reading in background"""
        self.running  = True
        self.callback = callback

        if self.sim_mode:
            thread = threading.Thread(
                target=self._simulate_can_loop,
                daemon=True
            )
        else:
            thread = threading.Thread(
                target=self._read_can_loop,
                daemon=True
            )
        thread.start()
        logger.info("CAN reader started")

    def _read_can_loop(self):
        """Live CAN reading loop"""
        try:
            import can
            bus = can.interface.Bus(
                channel=self.interface,
                bustype="socketcan"
            )
            while self.running:
                msg = bus.recv(timeout=1.0)
                if msg:
                    frame = CANFrame(
                        timestamp=datetime.now().isoformat(),
                        can_id=msg.arbitration_id,
                        length=msg.dlc,
                        data=bytes(msg.data),
                        interface=self.interface,
                        is_extended=msg.is_extended_id
                    )
                    self._process_frame(frame)
        except Exception as e:
            logger.error(f"CAN read error: {e}")
            self.sim_mode = True
            self._simulate_can_loop()

    def _simulate_can_loop(self):
        """Simulate CAN frames for testing"""
        import random
        import time

        sim_frames = [
            (0x0C0, lambda: struct.pack(">H", int(2200 + random.uniform(-100, 100) * 4))),
            (0x0D0, lambda: bytes([int(60 + random.uniform(-5, 5))])),
            (0x3D0, lambda: bytes([int(88 + 40 + random.uniform(-2, 2))])),
            (0x3B0, lambda: struct.pack(">H", int(14100 + random.uniform(-50, 50)))),
            (0x130, lambda: bytes([int(35 / 100 * 255)])),
        ]

        while self.running:
            for can_id, data_fn in sim_frames:
                frame = CANFrame(
                    timestamp=datetime.now().isoformat(),
                    can_id=can_id,
                    length=2,
                    data=data_fn(),
                    interface=self.interface
                )
                self._process_frame(frame)
                time.sleep(0.01)
            time.sleep(0.1)

    def _process_frame(self, frame: CANFrame):
        """Process and store a CAN frame"""
        decoded = self.decoder.decode_frame(frame)

        with self._lock:
            self.frame_buffer.append({
                "frame":   frame.to_dict(),
                "decoded": decoded
            })

        if self.callback:
            self.callback(frame, decoded)

    def get_latest_values(self) -> Dict:
        """Get most recent decoded values"""
        latest = {}
        with self._lock:
            for item in reversed(list(self.frame_buffer)):
                decoded = item.get("decoded", {})
                field   = decoded.get("field_name")
                if field and field not in latest:
                    latest[field] = decoded.get("value")
        return latest

    def stop(self):
        self.running = False
        logger.info("CAN reader stopped")
