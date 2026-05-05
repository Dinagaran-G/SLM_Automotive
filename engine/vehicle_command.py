"""
engine/vehicle_command.py
Vehicle Command Controller — Maps natural-language user commands
to CAN bus frames and JSON command payloads.

Supports: windows, doors, mirrors, lights, trunk, sunroof, climate.

Format Recommendation:
    - CAN Bus Frame : Industry standard for ECU-level communication
    - JSON          : Best for app-level / cloud / REST APIs
    - Both are generated so the downstream consumer can pick.
"""

import re
import json
import struct
import logging
from enum import IntEnum
from datetime import datetime
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────
#  ENUMS — Body-Control sub-systems
# ─────────────────────────────────────────────────

class WindowTarget(IntEnum):
    FRONT_LEFT   = 0x01
    FRONT_RIGHT  = 0x02
    REAR_LEFT    = 0x03
    REAR_RIGHT   = 0x04
    ALL          = 0xFF

class WindowAction(IntEnum):
    DOWN      = 0x01
    UP        = 0x02
    STOP      = 0x03
    AUTO_DOWN = 0x04
    AUTO_UP   = 0x05

class DoorTarget(IntEnum):
    FRONT_LEFT  = 0x01
    FRONT_RIGHT = 0x02
    REAR_LEFT   = 0x03
    REAR_RIGHT  = 0x04
    TRUNK       = 0x05
    ALL         = 0xFF

class DoorAction(IntEnum):
    LOCK   = 0x01
    UNLOCK = 0x02

class MirrorTarget(IntEnum):
    LEFT  = 0x01
    RIGHT = 0x02
    BOTH  = 0xFF

class MirrorAction(IntEnum):
    FOLD   = 0x01
    UNFOLD = 0x02
    ADJUST = 0x03

class LightTarget(IntEnum):
    HEADLIGHT     = 0x01
    TAIL          = 0x02
    FOG_FRONT     = 0x03
    FOG_REAR      = 0x04
    INTERIOR      = 0x05
    HAZARD        = 0x06
    TURN_LEFT     = 0x07
    TURN_RIGHT    = 0x08
    HIGH_BEAM     = 0x09
    ALL           = 0xFF

class LightAction(IntEnum):
    ON   = 0x01
    OFF  = 0x02
    AUTO = 0x03

class SunroofAction(IntEnum):
    OPEN   = 0x01
    CLOSE  = 0x02
    TILT   = 0x03
    STOP   = 0x04


# ─────────────────────────────────────────────────
#  CAN ARBITRATION IDS — Body Control Module (BCM)
# ─────────────────────────────────────────────────

BCM_CAN_IDS = {
    "window":  0x2A0,
    "door":    0x2B0,
    "mirror":  0x2C0,
    "light":   0x2D0,
    "sunroof": 0x2E0,
    "trunk":   0x2F0,
    "climate": 0x310,
}


# ─────────────────────────────────────────────────
#  DATA CLASSES
# ─────────────────────────────────────────────────

@dataclass
class CANCommand:
    """A CAN bus frame ready to be sent."""
    can_id:     int          # Arbitration ID  (e.g. 0x2A0)
    data:       bytes        # 8-byte payload
    dlc:        int = 8      # Data Length Code
    interface:  str = "can0"
    timestamp:  str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    @property
    def can_id_hex(self) -> str:
        return f"0x{self.can_id:04X}"

    @property
    def data_hex(self) -> str:
        return " ".join(f"{b:02X}" for b in self.data)

    def to_dict(self) -> dict:
        return {
            "can_id":    self.can_id_hex,
            "data_hex":  self.data_hex,
            "dlc":       self.dlc,
            "interface": self.interface,
            "timestamp": self.timestamp,
        }


@dataclass
class VehicleCommandResult:
    """Full result returned to the caller / UI."""
    success:       bool
    command_type:  str                 # "window", "door", …
    description:   str                 # human-readable summary
    can_frame:     Optional[CANCommand]
    json_payload:  Dict
    recommended_format: str            # "JSON" or "CAN" + reason


# ─────────────────────────────────────────────────
#  NL  →  INTENT  PARSER
# ─────────────────────────────────────────────────

# ── keyword maps (order matters for greedy matching)

_WINDOW_TARGETS = {
    "front left":   WindowTarget.FRONT_LEFT,
    "left front":   WindowTarget.FRONT_LEFT,
    "driver":       WindowTarget.FRONT_LEFT,
    "front right":  WindowTarget.FRONT_RIGHT,
    "right front":  WindowTarget.FRONT_RIGHT,
    "passenger":    WindowTarget.FRONT_RIGHT,
    "rear left":    WindowTarget.REAR_LEFT,
    "left rear":    WindowTarget.REAR_LEFT,
    "back left":    WindowTarget.REAR_LEFT,
    "rear right":   WindowTarget.REAR_RIGHT,
    "right rear":   WindowTarget.REAR_RIGHT,
    "back right":   WindowTarget.REAR_RIGHT,
    "right":        WindowTarget.FRONT_RIGHT,   # default "right" → front-right
    "left":         WindowTarget.FRONT_LEFT,
    "all":          WindowTarget.ALL,
}

_WINDOW_ACTIONS = {
    "down":       WindowAction.DOWN,
    "open":       WindowAction.DOWN,
    "lower":      WindowAction.DOWN,
    "roll down":  WindowAction.DOWN,
    "up":         WindowAction.UP,
    "close":      WindowAction.UP,
    "raise":      WindowAction.UP,
    "roll up":    WindowAction.UP,
    "stop":       WindowAction.STOP,
    "auto down":  WindowAction.AUTO_DOWN,
    "auto open":  WindowAction.AUTO_DOWN,
    "auto up":    WindowAction.AUTO_UP,
    "auto close": WindowAction.AUTO_UP,
}

_DOOR_TARGETS = {
    "front left":  DoorTarget.FRONT_LEFT,
    "driver":      DoorTarget.FRONT_LEFT,
    "front right": DoorTarget.FRONT_RIGHT,
    "passenger":   DoorTarget.FRONT_RIGHT,
    "rear left":   DoorTarget.REAR_LEFT,
    "rear right":  DoorTarget.REAR_RIGHT,
    "trunk":       DoorTarget.TRUNK,
    "boot":        DoorTarget.TRUNK,
    "all":         DoorTarget.ALL,
}

_LIGHT_TARGETS = {
    "headlights":  LightTarget.HEADLIGHT,
    "headlight":   LightTarget.HEADLIGHT,
    "headlamp":    LightTarget.HEADLIGHT,
    "tail lights": LightTarget.TAIL,
    "tail light":  LightTarget.TAIL,
    "fog lights":  LightTarget.FOG_FRONT,
    "fog light":   LightTarget.FOG_FRONT,
    "fog front":   LightTarget.FOG_FRONT,
    "fog rear":    LightTarget.FOG_REAR,
    "interior":    LightTarget.INTERIOR,
    "cabin":       LightTarget.INTERIOR,
    "dome":        LightTarget.INTERIOR,
    "hazards":     LightTarget.HAZARD,
    "hazard":      LightTarget.HAZARD,
    "high beams":  LightTarget.HIGH_BEAM,
    "high beam":   LightTarget.HIGH_BEAM,
}


# ─────────────────────────────────────────────────
#  VEHICLE COMMAND CONTROLLER
# ─────────────────────────────────────────────────

class VehicleCommandController:
    """
    Parse natural-language vehicle commands →  CAN frame + JSON.

    Usage:
        ctrl = VehicleCommandController()
        result = ctrl.parse_and_build("open right window down")
    """

    # ── regex patterns for intent detection
    _WINDOW_RE = re.compile(
        r"\b(open|close|roll\s?down|roll\s?up|lower|raise|"
        r"down|up|stop|auto\s?down|auto\s?up|auto\s?open|auto\s?close)"
        r"\b.*\bwindow\b"
        r"|\bwindow\b.*\b(open|close|roll\s?down|roll\s?up|lower|raise|"
        r"down|up|stop|auto\s?down|auto\s?up|auto\s?open|auto\s?close)\b",
        re.IGNORECASE,
    )
    _DOOR_RE = re.compile(
        r"\b(lock|unlock)\b.*\b(door|doors|car)\b"
        r"|\b(door|doors|car)\b.*\b(lock|unlock)\b",
        re.IGNORECASE,
    )
    _LIGHT_RE = re.compile(
        r"\b(turn\s?on|turn\s?off|switch\s?on|switch\s?off|on|off)\b.*"
        r"\b(headlights?|tail\s?lights?|fog\s?lights?|interior|cabin|dome|hazards?|high\s?beams?|lights?)\b"
        r"|\b(headlights?|tail\s?lights?|fog\s?lights?|interior|cabin|dome|hazards?|high\s?beams?|lights?)\b.*"
        r"\b(turn\s?on|turn\s?off|switch\s?on|switch\s?off|on|off)\b",
        re.IGNORECASE,
    )
    _MIRROR_RE = re.compile(
        r"\b(fold|unfold|adjust)\b.*\bmirror\b"
        r"|\bmirror\b.*\b(fold|unfold|adjust)\b",
        re.IGNORECASE,
    )
    _SUNROOF_RE = re.compile(
        r"\b(open|close|tilt|stop)\b.*\bsunroof\b"
        r"|\bsunroof\b.*\b(open|close|tilt|stop)\b",
        re.IGNORECASE,
    )
    _TRUNK_RE = re.compile(
        r"\b(open|close|pop)\b.*\b(trunk|boot|tailgate)\b"
        r"|\b(trunk|boot|tailgate)\b.*\b(open|close|pop)\b",
        re.IGNORECASE,
    )

    # ── public API ────────────────────────────

    def parse_and_build(self, text: str) -> Optional[VehicleCommandResult]:
        """
        Main entry point.  Returns VehicleCommandResult or None
        if the text is not a vehicle control command.
        """
        text_lower = text.lower().strip()

        if self._WINDOW_RE.search(text_lower):
            return self._build_window_cmd(text_lower)
        if self._DOOR_RE.search(text_lower):
            return self._build_door_cmd(text_lower)
        if self._LIGHT_RE.search(text_lower):
            return self._build_light_cmd(text_lower)
        if self._MIRROR_RE.search(text_lower):
            return self._build_mirror_cmd(text_lower)
        if self._SUNROOF_RE.search(text_lower):
            return self._build_sunroof_cmd(text_lower)
        if self._TRUNK_RE.search(text_lower):
            return self._build_trunk_cmd(text_lower)

        return None

    @staticmethod
    def is_vehicle_command(text: str) -> bool:
        """Quick boolean check — supports English, German, French, Spanish, Italian."""
        t = text.lower()

        # ── English actions / targets ──────────────────────────────────────
        action_kw = (
            "open", "close", "lock", "unlock", "fold", "unfold",
            "turn on", "turn off", "switch on", "switch off",
            "roll down", "roll up", "lower", "raise", "tilt", "pop",
            "set", "reduce", "increase", "decrease", "adjust", "change",
            "activate", "deactivate", "enable", "disable",
        )
        target_kw = (
            "window", "door", "mirror", "light", "headlight",
            "sunroof", "trunk", "boot", "hazard", "fog",
            "air conditioning", "air condition", "ac", "a/c",
            "temperature", "temp", "hvac", "climate",
            "heater", "heating", "fan speed", "fan",
            "ventilation", "blower", "defrost",
        )

        # ── German (Deutsch) ──────────────────────────────────────────────
        de_action_kw = (
            # open/close
            "öffne", "öffnen", "schließe", "schließen",
            # lock/unlock
            "verriegele", "verriegeln", "entriegele", "entriegeln",
            # on/off
            "einschalten", "ausschalten", "anschalten", "abstellen",
            "ein", "aus",
            # set/adjust
            "setze", "stellen", "erhöhe", "erhöhen", "reduziere",
            "reduzieren", "verringere", "verringern", "aktiviere",
            "aktivieren", "deaktiviere", "deaktivieren",
            "erhöhe", "senke", "einstellen", "anpassen",
        )
        de_target_kw = (
            # windows
            "fenster", "scheibe",
            # doors
            "tür", "türen",
            # mirrors
            "spiegel",
            # lights
            "licht", "lichter", "scheinwerfer", "nebelscheinwerfer",
            # sunroof
            "schiebedach", "dach",
            # trunk
            "kofferraum",
            # climate / HVAC
            "klimaanlage", "klima", "lüfter", "lüftergeschwindigkeit",
            "heizung", "temperatur", "gebläse", "belüftung",
            "entfrostung", "klimatisierung",
        )

        # ── French (Français) ────────────────────────────────────────────
        fr_action_kw = (
            "ouvrir", "ouvre", "fermer", "ferme",
            "allumer", "allume", "éteindre", "éteins",
            "activer", "active", "désactiver", "désactive",
            "augmenter", "augmente", "réduire", "réduis",
            "régler", "règle", "mettre",
        )
        fr_target_kw = (
            "fenêtre", "vitre", "porte", "rétroviseur",
            "lumière", "phares", "toit ouvrant",
            "climatisation", "clim", "chauffage",
            "ventilateur", "température", "ventilation",
        )

        # ── Spanish (Español) ────────────────────────────────────────────
        es_action_kw = (
            "abrir", "abre", "cerrar", "cierra",
            "encender", "enciende", "apagar", "apaga",
            "activar", "activa", "desactivar", "desactiva",
            "aumentar", "aumenta", "reducir", "reduce",
            "ajustar", "ajusta", "subir", "bajar",
        )
        es_target_kw = (
            "ventana", "puerta", "espejo", "luz", "luces",
            "techo solar", "maletero",
            "aire acondicionado", "aire", "calefacción",
            "ventilador", "temperatura", "ventilación",
        )

        # ── Italian (Italiano) ───────────────────────────────────────────
        it_action_kw = (
            "apri", "aprire", "chiudi", "chiudere",
            "accendi", "accendere", "spegni", "spegnere",
            "attiva", "attivare", "disattiva", "disattivare",
            "aumenta", "aumentare", "riduci", "ridurre",
            "imposta", "impostare", "regola", "regolare",
        )
        it_target_kw = (
            "finestrino", "porta", "specchio", "luce", "luci",
            "tetto apribile", "bagagliaio",
            "aria condizionata", "riscaldamento",
            "ventilatore", "temperatura", "ventilazione",
        )

        # ── Evaluate ─────────────────────────────────────────────────────
        has_en_action = any(kw in t for kw in action_kw)
        has_en_target = any(kw in t for kw in target_kw)

        has_de = (any(kw in t for kw in de_action_kw) and
                  any(kw in t for kw in de_target_kw))
        has_fr = (any(kw in t for kw in fr_action_kw) and
                  any(kw in t for kw in fr_target_kw))
        has_es = (any(kw in t for kw in es_action_kw) and
                  any(kw in t for kw in es_target_kw))
        has_it = (any(kw in t for kw in it_action_kw) and
                  any(kw in t for kw in it_target_kw))

        if has_de or has_fr or has_es or has_it:
            return True

        # Simpler English patterns like "right window down"
        if "window" in t and ("down" in t or "up" in t):
            return True

        # German single-word climate shorthand (e.g. "Klimaanlage ein")
        if any(kw in t for kw in ("klimaanlage", "klima", "lüfter", "heizung", "gebläse")):
            return True

        # English climate shorthand like "20°C" with target
        if any(kw in t for kw in ("ac", "a/c", "air condition", "hvac", "climate", "heater")):
            if any(kw in t for kw in ("degree", "°", "celsius", "fahrenheit", "on", "off",
                                       "set", "reduce", "increase", "temperature", "fan")):
                return True

        return has_en_action and has_en_target

    # ── WINDOW ────────────────────────────────

    def _build_window_cmd(self, text: str) -> VehicleCommandResult:
        target = self._match_first(text, _WINDOW_TARGETS, default=WindowTarget.FRONT_RIGHT)
        action = self._match_first(text, _WINDOW_ACTIONS, default=WindowAction.DOWN)

        # Extract percentage if any  (e.g. "50%", "halfway")
        pct = self._extract_pct(text, default=100 if action in (WindowAction.DOWN, WindowAction.AUTO_DOWN) else 0)

        # CAN payload  [target, action, pct, speed, 0,0,0,0]
        speed = 0x02  # normal
        data  = bytes([target, action, pct, speed, 0, 0, 0, 0])
        can   = CANCommand(can_id=BCM_CAN_IDS["window"], data=data)

        target_name = target.name.replace("_", " ").title()
        action_name = action.name.replace("_", " ").title()

        json_payload = {
            "command":   "window_control",
            "timestamp": datetime.now().isoformat(),
            "params": {
                "target":       target_name,
                "target_code":  f"0x{target:02X}",
                "action":       action_name,
                "action_code":  f"0x{action:02X}",
                "position_pct": pct,
                "speed":        "normal",
            },
            "can_frame": can.to_dict(),
        }

        desc = (
            f"Window {action_name} — {target_name}"
            + (f" to {pct}%" if pct not in (0, 100) else "")
        )

        return VehicleCommandResult(
            success=True,
            command_type="window",
            description=desc,
            can_frame=can,
            json_payload=json_payload,
            recommended_format=self._recommend_format("window"),
        )

    # ── DOOR ──────────────────────────────────

    def _build_door_cmd(self, text: str) -> VehicleCommandResult:
        target = self._match_first(text, _DOOR_TARGETS, default=DoorTarget.ALL)
        action = DoorAction.UNLOCK if "unlock" in text else DoorAction.LOCK

        data = bytes([target, action, 0, 0, 0, 0, 0, 0])
        can  = CANCommand(can_id=BCM_CAN_IDS["door"], data=data)

        target_name = target.name.replace("_", " ").title()
        action_name = action.name.title()

        json_payload = {
            "command":   "door_control",
            "timestamp": datetime.now().isoformat(),
            "params": {
                "target":      target_name,
                "target_code": f"0x{target:02X}",
                "action":      action_name,
                "action_code": f"0x{action:02X}",
            },
            "can_frame": can.to_dict(),
        }

        return VehicleCommandResult(
            success=True,
            command_type="door",
            description=f"Door {action_name} — {target_name}",
            can_frame=can,
            json_payload=json_payload,
            recommended_format=self._recommend_format("door"),
        )

    # ── LIGHT ─────────────────────────────────

    def _build_light_cmd(self, text: str) -> VehicleCommandResult:
        target = self._match_first(text, _LIGHT_TARGETS, default=LightTarget.HEADLIGHT)
        action = LightAction.OFF if ("off" in text) else LightAction.ON

        data = bytes([target, action, 0xFF, 0, 0, 0, 0, 0])  # 0xFF = brightness 100%
        can  = CANCommand(can_id=BCM_CAN_IDS["light"], data=data)

        target_name = target.name.replace("_", " ").title()
        action_name = action.name.title()

        json_payload = {
            "command":   "light_control",
            "timestamp": datetime.now().isoformat(),
            "params": {
                "target":      target_name,
                "target_code": f"0x{target:02X}",
                "action":      action_name,
                "action_code": f"0x{action:02X}",
                "brightness":  100,
            },
            "can_frame": can.to_dict(),
        }

        return VehicleCommandResult(
            success=True,
            command_type="light",
            description=f"Light {action_name} — {target_name}",
            can_frame=can,
            json_payload=json_payload,
            recommended_format=self._recommend_format("light"),
        )

    # ── MIRROR ────────────────────────────────

    def _build_mirror_cmd(self, text: str) -> VehicleCommandResult:
        target = MirrorTarget.RIGHT if "right" in text else (
            MirrorTarget.LEFT if "left" in text else MirrorTarget.BOTH
        )
        if "unfold" in text:
            action = MirrorAction.UNFOLD
        elif "adjust" in text:
            action = MirrorAction.ADJUST
        else:
            action = MirrorAction.FOLD

        data = bytes([target, action, 0, 0, 0, 0, 0, 0])
        can  = CANCommand(can_id=BCM_CAN_IDS["mirror"], data=data)

        target_name = target.name.replace("_", " ").title()
        action_name = action.name.title()

        json_payload = {
            "command":   "mirror_control",
            "timestamp": datetime.now().isoformat(),
            "params": {
                "target":      target_name,
                "target_code": f"0x{target:02X}",
                "action":      action_name,
                "action_code": f"0x{action:02X}",
            },
            "can_frame": can.to_dict(),
        }

        return VehicleCommandResult(
            success=True,
            command_type="mirror",
            description=f"Mirror {action_name} — {target_name}",
            can_frame=can,
            json_payload=json_payload,
            recommended_format=self._recommend_format("mirror"),
        )

    # ── SUNROOF ───────────────────────────────

    def _build_sunroof_cmd(self, text: str) -> VehicleCommandResult:
        if "tilt" in text:
            action = SunroofAction.TILT
        elif "close" in text:
            action = SunroofAction.CLOSE
        elif "stop" in text:
            action = SunroofAction.STOP
        else:
            action = SunroofAction.OPEN

        data = bytes([action, 0, 0, 0, 0, 0, 0, 0])
        can  = CANCommand(can_id=BCM_CAN_IDS["sunroof"], data=data)
        action_name = action.name.title()

        json_payload = {
            "command":   "sunroof_control",
            "timestamp": datetime.now().isoformat(),
            "params": {
                "action":      action_name,
                "action_code": f"0x{action:02X}",
            },
            "can_frame": can.to_dict(),
        }

        return VehicleCommandResult(
            success=True,
            command_type="sunroof",
            description=f"Sunroof {action_name}",
            can_frame=can,
            json_payload=json_payload,
            recommended_format=self._recommend_format("sunroof"),
        )

    # ── TRUNK ─────────────────────────────────

    def _build_trunk_cmd(self, text: str) -> VehicleCommandResult:
        action = 0x02 if "close" in text else 0x01  # 0x01=open, 0x02=close
        action_name = "Close" if action == 0x02 else "Open"

        data = bytes([DoorTarget.TRUNK, action, 0, 0, 0, 0, 0, 0])
        can  = CANCommand(can_id=BCM_CAN_IDS["trunk"], data=data)

        json_payload = {
            "command":   "trunk_control",
            "timestamp": datetime.now().isoformat(),
            "params": {
                "action":      action_name,
                "action_code": f"0x{action:02X}",
            },
            "can_frame": can.to_dict(),
        }

        return VehicleCommandResult(
            success=True,
            command_type="trunk",
            description=f"Trunk {action_name}",
            can_frame=can,
            json_payload=json_payload,
            recommended_format=self._recommend_format("trunk"),
        )

    # ── HELPERS ───────────────────────────────

    @staticmethod
    def _match_first(text: str, mapping: dict, default):
        """Return the first matching enum from a keyword→value map."""
        # Try longer keys first (greedy)
        for key in sorted(mapping, key=len, reverse=True):
            if key in text:
                return mapping[key]
        return default

    @staticmethod
    def _extract_pct(text: str, default: int = 100) -> int:
        """Extract a percentage value from text."""
        m = re.search(r'(\d{1,3})\s*%', text)
        if m:
            return min(int(m.group(1)), 100)
        if "half" in text or "halfway" in text:
            return 50
        if "quarter" in text:
            return 25
        if "fully" in text or "full" in text or "completely" in text:
            return 100
        return default

    @staticmethod
    def _recommend_format(cmd_type: str) -> str:
        """Return a recommendation string about which format to use."""
        return (
            "**Recommended: JSON** for application-level / cloud / REST API integration. "
            "Use **CAN Bus Frame** for direct ECU-level (Body Control Module) communication.\n\n"
            "• **JSON** — Human-readable, easy to validate, works across platforms, "
            "ideal for mobile apps, cloud services, and V2X communication.\n"
            "• **CAN Frame** — Industry-standard for in-vehicle networks, "
            "lowest latency, used by the BCM/gateway ECU directly."
        )


# ─────────────────────────────────────────────────
#  PRETTY FORMATTERS  (for UI / chat output)
# ─────────────────────────────────────────────────

def format_command_response(result: VehicleCommandResult) -> str:
    """
    Build a nicely formatted Markdown response showing
    both CAN and JSON formats side by side.
    """
    lines = []

    lines.append(f"### 🚗 Vehicle Command: {result.description}\n")

    # ── CAN Bus Frame ──
    can = result.can_frame
    lines.append("#### 📡 CAN Bus Frame (ECU-Level)")
    lines.append("```")
    lines.append(f"  Interface : {can.interface}")
    lines.append(f"  CAN ID    : {can.can_id_hex}  (Body Control Module — {result.command_type})")
    lines.append(f"  DLC       : {can.dlc}")
    lines.append(f"  Data      : [{can.data_hex}]")
    lines.append(f"  Timestamp : {can.timestamp}")
    lines.append("```\n")

    # ── Byte-level breakdown ──
    if result.command_type == "window":
        lines.append("**Byte Map:**")
        d = can.data
        lines.append(f"| Byte | Value | Meaning |")
        lines.append(f"|------|-------|---------|")
        lines.append(f"| 0 | `0x{d[0]:02X}` | Target window |")
        lines.append(f"| 1 | `0x{d[1]:02X}` | Action |")
        lines.append(f"| 2 | `0x{d[2]:02X}` | Position % ({d[2]}%) |")
        lines.append(f"| 3 | `0x{d[3]:02X}` | Speed (01=slow, 02=normal, 03=fast) |")
        lines.append(f"| 4-7 | `00` | Reserved |")
        lines.append("")

    # ── JSON Payload ──
    lines.append("#### 📋 JSON Command Payload (Application-Level)")
    lines.append("```json")
    lines.append(json.dumps(result.json_payload, indent=2))
    lines.append("```\n")

    # ── Recommendation ──
    lines.append("#### 💡 Format Recommendation")
    lines.append(result.recommended_format)
    lines.append("")

    return "\n".join(lines)
