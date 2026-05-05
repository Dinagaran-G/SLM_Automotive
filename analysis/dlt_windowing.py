"""
analysis/dlt_windowing.py
Shared DLT window preprocessing and anomaly categorization.
"""

import logging
from typing import List, Dict, Optional
from collections import Counter

logger = logging.getLogger(__name__)

# Module-level shared IDS instance (lazy-initialised on first use).
# Modules that want per-instance isolation should create their own IDSDetector.
_shared_ids = None


def get_shared_ids():
    """Return the module-level IDSDetector, creating it on first call."""
    global _shared_ids
    if _shared_ids is None:
        from analysis.ids_detector import IDSDetector
        from config import cfg
        _shared_ids = IDSDetector(
            baseline_path=getattr(cfg, "BASELINE_SAVE_PATH", None)
        )
    return _shared_ids


def build_time_windows(messages,
                       window_ms: int,
                       min_window_ms: int,
                       max_window_ms: int):
    """Split ordered DLT messages into fixed temporal windows."""
    if not messages:
        return []

    bounded_window_ms = max(min_window_ms, min(window_ms, max_window_ms))
    windows = []
    current_window = [messages[0]]
    win_start = messages[0].timestamp

    for msg in messages[1:]:
        elapsed_ms = (msg.timestamp - win_start).total_seconds() * 1000.0
        if elapsed_ms <= bounded_window_ms:
            current_window.append(msg)
        else:
            windows.append(current_window)
            current_window = [msg]
            win_start = msg.timestamp

    if current_window:
        windows.append(current_window)

    return windows


def summarize_window(messages,
                     index: int = 0,
                     baseline_context: str = "unknown") -> Dict:
    """Build a standard window summary consumed by analyzer and middleware."""
    if not messages:
        return {
            "window_index": index,
            "window_start": None,
            "window_end": None,
            "count": 0,
            "critical_count": 0,
            "warning_count": 0,
            "top_templates": [],
            "dtcs": [],
            "severity": "LOW",
            "baseline_context": baseline_context,
            "detection_latency_ms": 0.0,
        }

    template_counts = Counter(
        m.template_id for m in messages if m.template_id
    )
    dtcs = sorted(set(dtc for m in messages for dtc in m.dtcs))
    critical_count = sum(
        1 for m in messages if m.priority_class == "critical"
    )
    warning_count = sum(
        1 for m in messages if m.priority_class == "warning"
    )

    severity = "LOW"
    if critical_count > 0:
        severity = "HIGH"
    elif warning_count > 0:
        severity = "MEDIUM"

    start_ts = messages[0].timestamp
    end_ts = messages[-1].timestamp

    return {
        "window_index": index,
        "window_start": start_ts.isoformat(),
        "window_end": end_ts.isoformat(),
        "count": len(messages),
        "critical_count": critical_count,
        "warning_count": warning_count,
        "top_templates": template_counts.most_common(10),
        "dtcs": dtcs,
        "severity": severity,
        "baseline_context": baseline_context,
        "detection_latency_ms": (
            end_ts - start_ts
        ).total_seconds() * 1000.0,
    }


def detect_window_anomalies(window: Dict,
                            window_ms: int,
                            raw_messages: Optional[list] = None,
                            run_ids: bool = True) -> List[Dict]:
    """
    Classify sequence/frequency/timing/content/absence anomalies.

    Parameters
    ----------
    window       : summarize_window() output dict
    window_ms    : configured window duration
    raw_messages : original DLTMessage list (passed to IDS detectors)
    run_ids      : if True, also run the IDSDetector security checks
    """
    anomalies = []
    context = window.get("baseline_context", "unknown")

    if window.get("critical_count", 0) >= 3:
        anomalies.append({
            "category": "frequency",
            "score": 0.9,
            "detail": "High density of critical messages",
        })

    if window.get("dtcs") and context in ["parking", "engine_start", "unknown"]:
        anomalies.append({
            "category": "content",
            "score": 0.7,
            "detail": "Fault codes appear in low-load or unknown context",
        })

    if window.get("count", 0) <= 1 and context in ["highway", "urban", "unknown"]:
        anomalies.append({
            "category": "absence",
            "score": 0.6,
            "detail": "Unexpectedly sparse log activity",
        })

    templates = window.get("top_templates", [])
    if len(templates) >= 8:
        anomalies.append({
            "category": "sequence",
            "score": 0.55,
            "detail": "High template churn suggests unusual sequence",
        })

    if window.get("detection_latency_ms", 0.0) > (window_ms * 0.9):
        anomalies.append({
            "category": "timing",
            "score": 0.5,
            "detail": "Event spacing near upper timing bound",
        })

    # ── IDS security layer ────────────────────────────────────────────────
    if run_ids:
        try:
            ids = get_shared_ids()
            security_findings = ids.run_all(window, raw_messages or [])
            for finding in security_findings:
                # Tag security findings so callers can distinguish them
                finding.setdefault("source", "ids")
                anomalies.append(finding)

            if security_findings:
                score = ids.confidence_score(security_findings)
                label = ids.severity_label(score)
                logger.info(
                    "IDS window[%d]: score=%.3f label=%s findings=%d",
                    window.get("window_index", 0),
                    score, label, len(security_findings),
                )
        except Exception as exc:
            logger.warning("IDS detection failed: %s", exc)

    return anomalies
