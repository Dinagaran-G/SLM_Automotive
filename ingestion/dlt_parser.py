"""
ingestion/dlt_parser.py
Full AUTOSAR DLT Protocol Parser
Supports binary .dlt files, text exports, and live daemon stream
"""

import re
import struct
import socket
import threading
import logging
import time
import hashlib
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Iterator
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class DLTMessage:
    """Single parsed DLT log message"""
    timestamp:      datetime
    ecu_id:         str
    app_id:         str
    context_id:     str
    session_id:     int
    message_id:     int
    log_level:      str
    message_type:   str
    payload:        str
    raw_payload:    bytes = field(default_factory=bytes)
    dtcs:           List[str] = field(default_factory=list)
    sensor_values:  Dict[str, float] = field(default_factory=dict)
    error_codes:    List[str] = field(default_factory=list)
    severity:       str = "INFO"
    is_error:       bool = False
    is_critical:    bool = False
    needs_analysis: bool = False
    template_text:  str = ""
    template_id:    str = ""
    priority_class: str = "info"
    event_key:      str = ""
    delta_ms_prev_same_key: float = 0.0
    ingest_ts_monotonic: float = 0.0

    def to_dict(self) -> dict:
        return {
            "timestamp":     self.timestamp.isoformat(),
            "ecu_id":        self.ecu_id,
            "app_id":        self.app_id,
            "context_id":    self.context_id,
            "log_level":     self.log_level,
            "payload":       self.payload,
            "dtcs":          self.dtcs,
            "sensor_values": self.sensor_values,
            "severity":      self.severity,
            "is_error":      self.is_error,
            "is_critical":   self.is_critical,
            "template_id":   self.template_id,
            "priority_class": self.priority_class,
            "event_key":     self.event_key,
            "delta_ms_prev_same_key": self.delta_ms_prev_same_key,
        }

    def to_compact_string(self) -> str:
        ts = self.timestamp.strftime("%H:%M:%S.%f")[:12]
        return (
            f"[{ts}] {self.ecu_id}/{self.app_id}/{self.context_id}"
            f" [{self.log_level}] {self.payload[:120]}"
        )


class DLTBinaryParser:
    """Parse AUTOSAR DLT binary (.dlt) files"""

    DLT_STORAGE_HEADER = b"DLT\x01"

    LOG_LEVELS = {
        0x10: "FATAL",
        0x20: "ERROR",
        0x30: "WARN",
        0x40: "INFO",
        0x50: "DEBUG",
        0x60: "VERBOSE"
    }

    MSG_TYPES = {
        0x00: "LOG",
        0x01: "APP_TRACE",
        0x02: "NW_TRACE",
        0x03: "CONTROL"
    }

    SEVERITY_MAP = {
        "FATAL":   "CRITICAL",
        "ERROR":   "HIGH",
        "WARN":    "MEDIUM",
        "INFO":    "LOW",
        "DEBUG":   "LOW",
        "VERBOSE": "LOW"
    }

    def parse_file(self,
                   file_path: str,
                   filter_levels: List[str] = None
                   ) -> Iterator[DLTMessage]:
        """Parse DLT binary file, yield messages"""
        filter_levels = filter_levels or [
            "FATAL", "ERROR", "WARN"
        ]

        with open(file_path, "rb") as f:
            while True:
                storage_hdr = f.read(16)
                if len(storage_hdr) < 16:
                    break

                if storage_hdr[:4] != self.DLT_STORAGE_HEADER:
                    f.seek(-15, 1)
                    continue

                seconds      = struct.unpack("<I", storage_hdr[4:8])[0]
                microseconds = struct.unpack("<I", storage_hdr[8:12])[0]
                ecu_id = storage_hdr[12:16].decode(
                    "ascii", errors="replace"
                ).strip("\x00")
                timestamp = datetime.fromtimestamp(
                    seconds + microseconds / 1e6
                )

                std_hdr = f.read(4)
                if len(std_hdr) < 4:
                    break

                header_type = std_hdr[0]
                length = struct.unpack(">H", std_hdr[2:4])[0]

                has_ecu_id    = bool(header_type & 0x04)
                has_session   = bool(header_type & 0x08)
                has_timestamp = bool(header_type & 0x10)

                session_id = 0
                if has_ecu_id:
                    eb = f.read(4)
                    if len(eb) == 4:
                        ecu_id = eb.decode(
                            "ascii", errors="replace"
                        ).strip("\x00")
                if has_session:
                    sb = f.read(4)
                    if len(sb) == 4:
                        session_id = struct.unpack(">I", sb)[0]
                if has_timestamp:
                    f.read(4)

                ext_hdr = f.read(10)
                if len(ext_hdr) < 10:
                    break

                msin     = ext_hdr[0]
                num_args = ext_hdr[1]
                app_id   = ext_hdr[2:6].decode(
                    "ascii", errors="replace"
                ).strip("\x00")
                ctx_id   = ext_hdr[6:10].decode(
                    "ascii", errors="replace"
                ).strip("\x00")

                log_level_byte = msin & 0xF0
                log_level = self.LOG_LEVELS.get(
                    log_level_byte, "UNKNOWN"
                )
                msg_type  = self.MSG_TYPES.get(
                    (msin & 0x0E) >> 1, "UNKNOWN"
                )

                hdr_size = 4
                if has_ecu_id:    hdr_size += 4
                if has_session:   hdr_size += 4
                if has_timestamp: hdr_size += 4
                hdr_size += 10

                payload_size = length - hdr_size
                if payload_size <= 0 or payload_size > 65536:
                    continue

                raw_payload = f.read(payload_size)
                payload_text = self._decode_payload(
                    raw_payload, num_args
                )

                if (filter_levels and
                        log_level not in filter_levels):
                    continue

                msg = self._build_message(
                    timestamp, ecu_id, app_id, ctx_id,
                    session_id, log_level, msg_type,
                    payload_text, raw_payload
                )
                yield msg

    def _decode_payload(self, raw: bytes,
                         num_args: int) -> str:
        """Decode DLT payload arguments"""
        parts  = []
        offset = 0

        for _ in range(num_args):
            if offset + 4 > len(raw):
                break
            type_info = struct.unpack(
                "<I", raw[offset:offset+4]
            )[0]
            offset += 4

            if type_info & 0x200:           # String
                if offset + 2 > len(raw):
                    break
                str_len = struct.unpack(
                    "<H", raw[offset:offset+2]
                )[0]
                offset += 2
                if offset + str_len <= len(raw):
                    text = raw[offset:offset+str_len].decode(
                        "utf-8", errors="replace"
                    ).strip("\x00")
                    parts.append(text)
                    offset += str_len
            elif type_info & 0x10:          # Integer
                type_len = (type_info >> 4) & 0x0F
                sizes = {1: "B", 2: "H", 4: "I", 8: "Q"}
                fmt   = sizes.get(type_len, "I")
                if offset + type_len <= len(raw):
                    val = struct.unpack(
                        f"<{fmt}",
                        raw[offset:offset+type_len]
                    )[0]
                    parts.append(str(val))
                    offset += type_len
            elif type_info & 0x20:          # Float
                if offset + 4 <= len(raw):
                    val = struct.unpack(
                        "<f", raw[offset:offset+4]
                    )[0]
                    parts.append(f"{val:.3f}")
                    offset += 4
            else:
                break

        return " ".join(parts) if parts else raw.decode(
            "utf-8", errors="replace"
        )

    def _build_message(self, timestamp, ecu_id, app_id,
                        ctx_id, session_id, log_level,
                        msg_type, payload, raw_payload
                        ) -> DLTMessage:
        """Build DLTMessage with extracted data"""
        msg = DLTMessage(
            timestamp=timestamp,
            ecu_id=ecu_id,
            app_id=app_id,
            context_id=ctx_id,
            session_id=session_id,
            message_id=0,
            log_level=log_level,
            message_type=msg_type,
            payload=payload,
            raw_payload=raw_payload
        )
        msg.dtcs          = self._extract_dtcs(payload)
        msg.sensor_values = self._extract_sensors(payload)
        msg.error_codes   = self._extract_error_codes(payload)
        msg.is_error      = log_level in ["FATAL", "ERROR"]
        msg.is_critical   = log_level == "FATAL"
        msg.needs_analysis= msg.is_error or bool(msg.dtcs)
        msg.severity      = self.SEVERITY_MAP.get(
            log_level, "LOW"
        )
        msg.template_text = self._extract_template(payload)
        msg.template_id = hashlib.md5(
            msg.template_text.encode("utf-8", errors="ignore")
        ).hexdigest()[:10]
        msg.priority_class = self._priority_from_level(log_level)
        msg.event_key = (
            f"{msg.ecu_id}:{msg.app_id}:{msg.context_id}:{msg.template_id}"
        )
        msg.ingest_ts_monotonic = time.monotonic()
        return msg

    def _priority_from_level(self, log_level: str) -> str:
        if log_level in ["FATAL", "ERROR"]:
            return "critical"
        if log_level == "WARN":
            return "warning"
        return "info"

    def _extract_template(self, text: str) -> str:
        """Lightweight template extraction via token normalization."""
        if not text:
            return ""
        norm = text.upper()
        norm = re.sub(r"0X[0-9A-F]+", "<HEX>", norm)
        norm = re.sub(r"\b[PBCU][0-9]{4}\b", "<DTC>", norm)
        norm = re.sub(r"\b\d+\.\d+\b", "<FLOAT>", norm)
        norm = re.sub(r"\b\d+\b", "<INT>", norm)
        return norm.strip()

    def _extract_dtcs(self, text: str) -> List[str]:
        return list(set(re.findall(
            r"\b[PBCU][0-9]{4}\b", text.upper()
        )))

    def _extract_sensors(self,
                           text: str) -> Dict[str, float]:
        sensors  = {}
        patterns = [
            (r"RPM[:\s=]+([0-9]+(?:\.[0-9]+)?)",        "rpm"),
            (r"COOLANT[:\s=]+([0-9]+(?:\.[0-9]+)?)",    "coolant_temp"),
            (r"TEMP[:\s=]+([0-9]+(?:\.[0-9]+)?)",       "coolant_temp"),
            (r"OIL_PRESS[:\s=]+([0-9]+(?:\.[0-9]+)?)",  "oil_pressure"),
            (r"VOLTAGE[:\s=]+([0-9]+(?:\.[0-9]+)?)",    "battery_voltage"),
            (r"SPEED[:\s=]+([0-9]+(?:\.[0-9]+)?)",      "speed_kmh"),
            (r"FUEL[:\s=]+([0-9]+(?:\.[0-9]+)?)",       "fuel_level"),
        ]
        for pattern, name in patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                try:
                    sensors[name] = float(m.group(1))
                except ValueError:
                    pass
        return sensors

    def _extract_error_codes(self,
                               text: str) -> List[str]:
        return list(set(re.findall(
            r"0x[0-9A-Fa-f]{4,8}", text
        )))


class DLTTextParser:
    """Parse human-readable DLT text log exports"""

    LINE_RE = re.compile(
        r"(\d+)\s+"
        r"(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s+"
        r"(\w+)\s+(\w+)\s+(\w+)\s+(\w+)\s+(.+)$"
    )

    SEVERITY_MAP = {
        "FATAL": "CRITICAL",
        "ERROR": "HIGH",
        "WARN":  "MEDIUM",
        "INFO":  "LOW"
    }

    def parse_file(self,
                   file_path: str,
                   filter_errors_only: bool = True
                   ) -> List[DLTMessage]:
        """Parse DLT text export file"""
        messages = []
        binary_parser = DLTBinaryParser()

        with open(file_path, "r",
                  encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                msg = self._parse_line(
                    line, binary_parser
                )
                if msg:
                    if filter_errors_only:
                        if msg.log_level in [
                            "FATAL", "ERROR", "WARN"
                        ]:
                            messages.append(msg)
                    else:
                        messages.append(msg)
        return messages

    def _parse_line(self, line: str,
                     binary_parser) -> Optional[DLTMessage]:
        m = self.LINE_RE.match(line)
        if not m:
            return None
        try:
            idx, ts_str, ecu, app, ctx, level, payload = \
                m.groups()
            timestamp = datetime.strptime(
                ts_str.strip(), "%Y/%m/%d %H:%M:%S.%f"
            )
            level_upper = level.upper()
            msg = DLTMessage(
                timestamp=timestamp,
                ecu_id=ecu,
                app_id=app,
                context_id=ctx,
                session_id=0,
                message_id=int(idx),
                log_level=level_upper,
                message_type="LOG",
                payload=payload
            )
            msg.dtcs          = binary_parser._extract_dtcs(payload)
            msg.sensor_values = binary_parser._extract_sensors(payload)
            msg.is_error      = level_upper in ["FATAL", "ERROR"]
            msg.is_critical   = level_upper == "FATAL"
            msg.needs_analysis= msg.is_error or bool(msg.dtcs)
            msg.severity      = self.SEVERITY_MAP.get(
                level_upper, "LOW"
            )
            msg.template_text = binary_parser._extract_template(payload)
            msg.template_id = hashlib.md5(
                msg.template_text.encode("utf-8", errors="ignore")
            ).hexdigest()[:10]
            msg.priority_class = binary_parser._priority_from_level(
                level_upper
            )
            msg.event_key = (
                f"{msg.ecu_id}:{msg.app_id}:{msg.context_id}:{msg.template_id}"
            )
            msg.ingest_ts_monotonic = time.monotonic()
            return msg
        except Exception:
            return None


class DLTLiveReader:
    """Connect to DLT daemon and read live messages"""

    def __init__(self,
                 host: str = "localhost",
                 port: int = 3490):
        self.host           = host
        self.port           = port
        self.socket         = None
        self.running        = False
        self.message_queue  = []
        self._lock          = threading.Lock()
        self.binary_parser  = DLTBinaryParser()

    def connect(self) -> bool:
        try:
            self.socket = socket.socket(
                socket.AF_INET, socket.SOCK_STREAM
            )
            self.socket.connect((self.host, self.port))
            self.socket.settimeout(5.0)
            logger.info(
                f"Connected to DLT daemon "
                f"{self.host}:{self.port}"
            )
            return True
        except Exception as e:
            logger.warning(
                f"DLT daemon unavailable: {e}"
            )
            return False

    def start_reading(self,
                       callback=None,
                       filter_levels: List[str] = None):
        self.running       = True
        self.filter_levels = filter_levels or [
            "FATAL", "ERROR"
        ]
        self.callback      = callback

        thread = threading.Thread(
            target=self._read_loop,
            daemon=True
        )
        thread.start()
        logger.info("DLT live reader started")

    def _read_loop(self):
        buffer = b""
        while self.running:
            try:
                data = self.socket.recv(4096)
                if not data:
                    break
                buffer += data

                while len(buffer) >= 20:
                    idx = buffer.find(
                        DLTBinaryParser.DLT_STORAGE_HEADER
                    )
                    if idx == -1:
                        buffer = buffer[-4:]
                        break
                    if idx > 0:
                        buffer = buffer[idx:]
                    if len(buffer) < 20:
                        break

                    length    = struct.unpack(
                        ">H", buffer[18:20]
                    )[0]
                    total_len = 16 + length
                    if len(buffer) < total_len:
                        break

                    msg_bytes = buffer[:total_len]
                    buffer    = buffer[total_len:]
                    msg = self._parse_bytes(msg_bytes)

                    if (msg and
                            msg.log_level in self.filter_levels):
                        with self._lock:
                            self.message_queue.append(msg)
                        if self.callback:
                            self.callback(msg)

            except socket.timeout:
                continue
            except Exception as e:
                if self.running:
                    logger.error(f"DLT read error: {e}")
                break

    def _parse_bytes(self,
                      data: bytes) -> Optional[DLTMessage]:
        try:
            seconds   = struct.unpack("<I", data[4:8])[0]
            microsecs = struct.unpack("<I", data[8:12])[0]
            ecu_id    = data[12:16].decode(
                "ascii", errors="replace"
            ).strip("\x00")
            timestamp = datetime.fromtimestamp(
                seconds + microsecs / 1e6
            )
            if len(data) < 30:
                return None

            app_id = data[22:26].decode(
                "ascii", errors="replace"
            ).strip("\x00")
            ctx_id = data[26:30].decode(
                "ascii", errors="replace"
            ).strip("\x00")
            msin   = data[20]

            log_level = DLTBinaryParser.LOG_LEVELS.get(
                msin & 0xF0, "UNKNOWN"
            )
            payload   = data[30:].decode(
                "utf-8", errors="replace"
            )

            return self.binary_parser._build_message(
                timestamp, ecu_id, app_id, ctx_id,
                0, log_level, "LOG", payload, data[30:]
            )
        except Exception:
            return None

    def get_messages(self) -> List[DLTMessage]:
        with self._lock:
            msgs = self.message_queue.copy()
            self.message_queue.clear()
            return msgs

    def stop(self):
        """Stop live reader and close socket cleanly."""
        self.running = False
        if self.socket:
            try:
                self.socket.close()
            except Exception:
                pass
        logger.info("DLT live reader stopped")
