"""
analysis/ids_detector.py
Automotive Intrusion Detection System (IDS)

Implements five detection layers:
  1. Injection   — event_key not seen during baseline learning
  2. Replay      — identical ordered template sequence repeated across windows
  3. DoS/Flood   — single source dominates a window by message count
  4. Impersonation — clock-skew deviation on per-event-key delta_ms timing
  5. Fuzzing     — elevated parse-error / malformed-field ratio

Each detector returns {"category", "score" (0–1), "detail"}.
Confidence score combines all triggered detectors via weighted sum.
Threshold > 0.6 → ALERT, 0.3–0.6 → LOG_ONLY, < 0.3 → benign.
"""

import json
import logging
import math
import os
import copy
from collections import defaultdict, deque
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Weights for confidence aggregation ───────────────────────────────────────
_WEIGHTS = {
    "injection":      0.35,
    "replay":         0.30,
    "dos":            0.25,
    "impersonation":  0.25,
    "fuzzing":        0.20,
}

# ── Graduated response thresholds ─────────────────────────────────────────────
ALERT_THRESHOLD    = 0.60   # generate immediate alert
LOG_ONLY_THRESHOLD = 0.30   # log for later analysis


# ─────────────────────────────────────────────────────────────────────────────
class IDSDetector:
    """
    Multi-layer intrusion detection for automotive DLT / CAN streams.

    Designed to be a drop-in companion to detect_window_anomalies().
    Call run_all(window_summary, raw_messages) after each window flush.
    """

    def __init__(self, baseline_path: Optional[str] = None):
        """
        Parameters
        ----------
        baseline_path : str, optional
            Path to the JSON baseline file written by the DLT middleware.
            If None, injection detection is skipped until a baseline is loaded.
        """
        # ── Baseline event keys (for injection detection) ─────────────────
        self._baseline_keys: set = set()
        self._baseline_loaded = False
        if baseline_path:
            self.load_baseline(baseline_path)

        # ── Replay state: rolling buffer of window template fingerprints ──
        #    Each entry is a tuple (template_sequence_hash,)
        self._window_fingerprints: deque = deque(maxlen=50)

        # ── Impersonation state: per-event-key timing statistics ──────────
        #    {event_key: {"mean": float, "m2": float, "count": int}}
        #    Welford's online algorithm for running mean/variance
        self._timing_stats: Dict[str, Dict] = defaultdict(
            lambda: {"mean": 0.0, "m2": 0.0, "count": 0}
        )

        # ── Fuzzing state: rolling parse-error counters ────────────────────
        self._total_messages = 0
        self._bad_messages   = 0

    # ─────────────────────────────────────────── public API ──────────────────

    def load_baseline(self, path: str) -> None:
        """Load a previously saved DLT baseline and extract event keys."""
        if not os.path.exists(path):
            logger.warning("IDS: baseline file not found: %s", path)
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            # Support both a plain list of keys and a dict with an
            # "event_keys" sub-key (either format works).
            if isinstance(data, list):
                self._baseline_keys = set(data)
            elif isinstance(data, dict):
                self._baseline_keys = set(
                    data.get("event_keys", [])
                )
            self._baseline_loaded = True
            logger.info(
                "IDS: loaded %d baseline event keys from %s",
                len(self._baseline_keys), path,
            )
        except Exception as exc:
            logger.error("IDS: failed to load baseline: %s", exc)

    def register_baseline_key(self, event_key: str) -> None:
        """
        Add a single event key to the known-good baseline at runtime.
        Both the full key ({ecu}:{app}:{ctx}:{template_id}) and the
        source-only key ({ecu}:{app}:{ctx}) are stored so the injection
        detector can tolerate new-but-legitimate message templates from
        trusted ECU/App/Context triples.
        """
        self._baseline_keys.add(event_key)
        # Also whitelist the source triple without template_id
        parts = event_key.split(":")
        if len(parts) >= 3:
            self._baseline_keys.add(":".join(parts[:3]))
        self._baseline_loaded = True

    def update_timing(self, event_key: str, delta_ms: float) -> None:
        """
        Feed a timing observation for a specific event key so the
        impersonation detector can maintain running statistics.
        Call this from the middleware enrichment step for every message.
        """
        s = self._timing_stats[event_key]
        s["count"] += 1
        delta = delta_ms - s["mean"]
        s["mean"] += delta / s["count"]
        s["m2"]   += delta * (delta_ms - s["mean"])

    def record_parse_result(self, success: bool) -> None:
        """
        Call once per parsed message: success=True for a well-formed
        message, success=False for a rejected / malformed one.
        Used by the fuzzing detector.
        """
        self._total_messages += 1
        if not success:
            self._bad_messages += 1

    def snapshot(self) -> Dict:
        """
        Capture current detector state for later restore.
        Use after baseline warm-up so each test case starts
        from the same clean baseline state.
        """
        return {
            "baseline_keys":    set(self._baseline_keys),
            "baseline_loaded":  self._baseline_loaded,
            "timing_stats":     copy.deepcopy(dict(self._timing_stats)),
            "window_fingerprints": deque(self._window_fingerprints,
                                         maxlen=self._window_fingerprints.maxlen),
            "total_messages":   self._total_messages,
            "bad_messages":     self._bad_messages,
        }

    def restore(self, snap: Dict) -> None:
        """
        Restore detector state to a previously taken snapshot.
        Clears any cross-test contamination.
        """
        self._baseline_keys    = set(snap["baseline_keys"])
        self._baseline_loaded  = snap["baseline_loaded"]
        self._timing_stats     = defaultdict(
            lambda: {"mean": 0.0, "m2": 0.0, "count": 0},
            {k: dict(v) for k, v in snap["timing_stats"].items()},
        )
        self._window_fingerprints = deque(
            snap["window_fingerprints"],
            maxlen=self._window_fingerprints.maxlen,
        )
        self._total_messages = snap["total_messages"]
        self._bad_messages   = snap["bad_messages"]

    def run_all(self,
                window: Dict,
                raw_messages: Optional[list] = None
                ) -> List[Dict]:
        """
        Run all detectors against a completed window summary.

        Parameters
        ----------
        window       : dict — output of summarize_window()
        raw_messages : list of DLTMessage objects (needed for
                       injection and replay detectors).

        Returns a list of {"category", "score", "detail"} dicts.
        """
        findings: List[Dict] = []

        findings.extend(self.detect_injection(window, raw_messages or []))
        findings.extend(self.detect_replay(window, raw_messages or []))
        findings.extend(self.detect_dos(window, raw_messages or []))
        findings.extend(self.detect_impersonation(raw_messages or []))
        findings.extend(self.detect_fuzzing())

        return findings

    def confidence_score(self, findings: List[Dict]) -> float:
        """
        Weighted confidence score in [0, 1] across all triggered detectors.

        Normalises by the sum of *triggered* detector weights so a single
        high-confidence finding (e.g. fuzzing=0.90) scores 0.90, not 0.13.
        A small corroboration bonus rewards multiple independent detectors.
        """
        best: Dict[str, float] = {}
        for f in findings:
            cat = f["category"]
            best[cat] = max(best.get(cat, 0.0), f["score"])

        if not best:
            return 0.0

        triggered_weight = sum(_WEIGHTS.get(cat, 0.1) for cat in best)
        weighted_sum = sum(
            _WEIGHTS.get(cat, 0.1) * score
            for cat, score in best.items()
        )
        raw = weighted_sum / max(triggered_weight, 1e-6)

        # Corroboration bonus: each additional independent detector adds up
        # to 0.15 total (prevents a single weak signal from over-inflating).
        n_triggered = len(best)
        corroboration = (n_triggered - 1) / len(_WEIGHTS) * 0.15

        return min(1.0, raw + corroboration)

    def severity_label(self, score: float) -> str:
        """Map confidence score to response label."""
        if score >= ALERT_THRESHOLD:
            return "ALERT"
        if score >= LOG_ONLY_THRESHOLD:
            return "LOG_ONLY"
        return "BENIGN"

    # ─────────────────────────────────────────── detectors ───────────────────

    def detect_injection(self,
                         window: Dict,
                         raw_messages: list) -> List[Dict]:
        """
        Injection: messages from an ECU:App:Context triple that was never
        seen during baseline learning.

        We whitelist both the full event_key AND the source-only triple
        ({ecu}:{app}:{ctx}) so that legitimate ECUs sending new message
        content do not raise false positives.  Only truly unknown source
        triples are flagged.
        """
        if not self._baseline_loaded or not raw_messages:
            return []

        unknown_keys = []
        for msg in raw_messages:
            key = getattr(msg, "event_key", "")
            if not key:
                continue
            # Source triple without template_id
            parts  = key.split(":")
            triple = ":".join(parts[:3]) if len(parts) >= 3 else key
            if triple not in self._baseline_keys and key not in self._baseline_keys:
                unknown_keys.append(triple)

        if not unknown_keys:
            return []

        unique_unknown = len(set(unknown_keys))
        total          = len(raw_messages)
        ratio          = unique_unknown / max(total, 1)

        score = min(0.95, 0.5 + ratio * 0.5)
        return [{
            "category": "injection",
            "score":    round(score, 3),
            "detail": (
                f"{unique_unknown} unknown ECU:App:Ctx source(s) in window "
                f"({ratio*100:.1f}% of {total} messages). "
                f"First unknown: {unknown_keys[0]}"
            ),
        }]

    def detect_replay(self,
                      window: Dict,
                      raw_messages: list) -> List[Dict]:
        """
        Replay: the ordered template_id sequence of this window matches
        a recently seen window fingerprint.

        Only the last 10 windows are checked (not the full 50-entry
        buffer) to avoid matching legitimate recurring normal-operation
        patterns that happen to share structure across separate drives.
        delta_ms_prev_same_key collapsing to near-zero is a secondary signal.
        """
        if not raw_messages:
            return []

        seq = tuple(
            getattr(m, "template_id", "") for m in raw_messages
            if getattr(m, "template_id", "")
        )
        if not seq:
            return []

        fingerprint = hash(seq)

        # Check for timing collapse (deltas all near-zero but positive —
        # default 0.0 means "not seen before", so require d > 0)
        deltas = [
            getattr(m, "delta_ms_prev_same_key", -1.0)
            for m in raw_messages
            if getattr(m, "delta_ms_prev_same_key", -1.0) > 0
        ]
        timing_collapse = (
            len(deltas) > 3 and
            sum(1 for d in deltas if d < 5.0) / len(deltas) > 0.8
        )

        # Replay fingerprinting is only meaningful on windows with
        # substantial content (burst windows).  Sparse windows (≤4 unique
        # templates) are common in normal operation and would produce many
        # spurious matches — skip the fingerprint check for them.
        if len(seq) < 5:
            self._window_fingerprints.append(fingerprint)
            if timing_collapse:
                return [{
                    "category": "replay",
                    "score":    0.45,
                    "detail": (
                        "Timing collapse in sparse window: >80% of seen "
                        "deltas are < 5ms. Possible replay or burst injection."
                    ),
                }]
            return []

        if fingerprint in list(self._window_fingerprints)[-10:]:
            score = 0.90 if timing_collapse else 0.75
            self._window_fingerprints.append(fingerprint)
            return [{
                "category": "replay",
                "score":    score,
                "detail": (
                    f"Window template sequence matches a previous window "
                    f"(fingerprint {fingerprint & 0xFFFF:04X}). "
                    + ("Timing collapse detected." if timing_collapse else "")
                ),
            }]

        self._window_fingerprints.append(fingerprint)

        # Partial match: timing collapse alone (weaker signal)
        if timing_collapse:
            return [{
                "category": "replay",
                "score":    0.45,
                "detail": (
                    "Timing collapse: >80% of messages have near-zero "
                    "delta_ms_prev_same_key. Possible replay or burst injection."
                ),
            }]

        return []

    def detect_dos(self,
                   window: Dict,
                   raw_messages: list) -> List[Dict]:
        """
        DoS/Flood: a single ECU:App source dominates the window by message
        count (>70% of all messages), or total count exceeds the per-window
        cap (DLT_MAX_MSG_PER_WINDOW fired).
        """
        if not raw_messages:
            return []

        findings: List[Dict] = []
        total = len(raw_messages)

        # Per-source dominance
        source_counts: Dict[str, int] = defaultdict(int)
        for msg in raw_messages:
            ecu = getattr(msg, "ecu_id", "UNKN")
            app = getattr(msg, "app_id", "UNKN")
            source_counts[f"{ecu}:{app}"] += 1

        if source_counts and total >= 30:  # minimum threshold to avoid FP on small windows
            top_source, top_count = max(
                source_counts.items(), key=lambda x: x[1]
            )
            ratio = top_count / max(total, 1)
            if ratio > 0.70:
                score = min(0.92, 0.55 + ratio * 0.4)
                findings.append({
                    "category": "dos",
                    "score":    round(score, 3),
                    "detail": (
                        f"Source {top_source} accounts for "
                        f"{top_count}/{total} messages "
                        f"({ratio*100:.1f}%) — possible flood attack."
                    ),
                })

        # Cap-firing signal
        from config import cfg
        cap = getattr(cfg, "DLT_MAX_MSG_PER_WINDOW", 1000)
        if total >= cap:
            findings.append({
                "category": "dos",
                "score":    0.70,
                "detail": (
                    f"Window hit DLT_MAX_MSG_PER_WINDOW cap ({cap}). "
                    "Sustained high-volume transmission from bus."
                ),
            })

        return findings

    def detect_impersonation(self, raw_messages: list) -> List[Dict]:
        """
        ECU Impersonation via clock-skew analysis (Cho & Shin method).
        For each event_key update timing stats; flag keys whose current
        delta_ms deviates > 4 standard deviations from learned mean.
        Only triggered once per key per window (worst offender reported).
        """
        if not raw_messages:
            return []

        suspicious: List[Dict] = []

        for msg in raw_messages:
            key   = getattr(msg, "event_key", "")
            delta = getattr(msg, "delta_ms_prev_same_key", -1.0)
            if not key or delta < 0:
                continue

            s = self._timing_stats[key]
            if s["count"] < 10:
                # Not enough samples to compute reliable stats
                self.update_timing(key, delta)
                continue

            variance = s["m2"] / s["count"] if s["count"] > 1 else 0.0
            std      = math.sqrt(variance) if variance > 0 else 0.0

            # Use effective_std with a floor of 10% of mean to avoid
            # near-zero variance (synthetic/deterministic data) producing
            # spurious z-scores on tiny timing jitter.
            effective_std = max(std, s["mean"] * 0.10, 1.0)
            # Also require a minimum absolute deviation (50 ms) so normal
            # scheduling jitter never triggers impersonation alerts.
            abs_dev = abs(delta - s["mean"])
            if abs_dev > max(50.0, s["mean"] * 0.20):
                z_score = abs_dev / effective_std
                if z_score > 4.0:
                    suspicious.append({
                        "key":     key,
                        "z_score": z_score,
                        "delta":   delta,
                        "mean":    s["mean"],
                        "std":     effective_std,
                    })

            self.update_timing(key, delta)

        if not suspicious:
            return []

        worst = max(suspicious, key=lambda x: x["z_score"])
        score = min(0.90, 0.50 + (worst["z_score"] - 4.0) * 0.05)
        return [{
            "category": "impersonation",
            "score":    round(score, 3),
            "detail": (
                f"Clock-skew anomaly on {worst['key']}: "
                f"delta={worst['delta']:.1f}ms "
                f"vs learned mean={worst['mean']:.1f}ms "
                f"±{worst['std']:.1f}ms (z={worst['z_score']:.1f}). "
                f"{len(suspicious)} key(s) flagged this window."
            ),
        }]

    def detect_fuzzing(self) -> List[Dict]:
        """
        Fuzzing: ratio of malformed / rejected messages to total is high.
        Resets counters after each window so score is per-window.
        """
        if self._total_messages == 0:
            return []

        ratio = self._bad_messages / self._total_messages
        total = self._total_messages
        bad   = self._bad_messages

        # Reset for next window
        self._total_messages = 0
        self._bad_messages   = 0

        if ratio < 0.05:
            return []

        score = min(0.90, 0.40 + ratio * 0.60)
        return [{
            "category": "fuzzing",
            "score":    round(score, 3),
            "detail": (
                f"{bad}/{total} messages malformed in this window "
                f"({ratio*100:.1f}%). "
                "Possible parser fuzzing or corrupt bus traffic."
            ),
        }]
