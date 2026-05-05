"""
analysis/dlt_analyzer.py
LLM-powered DLT log analysis engine
"""

import re
import logging
from typing import List, Dict, Optional
from datetime import datetime
from ingestion.dlt_parser import (
    DLTMessage, DLTBinaryParser, DLTTextParser
)
from engine.llm_engine import LLMEngine
from engine.context_builder import ContextBuilder
from config import cfg
from analysis.dlt_windowing import (
    build_time_windows,
    summarize_window,
    detect_window_anomalies,
)

logger = logging.getLogger(__name__)


class DLTAnalyzer:
    """
    Complete DLT log analysis using LLM.
    Handles files of any size via intelligent chunking.
    """

    def __init__(self, llm_engine: LLMEngine):
        self.llm            = llm_engine
        self.binary_parser  = DLTBinaryParser()
        self.text_parser    = DLTTextParser()
        self.ctx_builder    = ContextBuilder()

    # ── FILE ANALYSIS ─────────────────────────────

    def analyze_file(self,
                      file_path: str,
                      deep_analysis: bool = True) -> Dict:
        """Analyze complete DLT log file"""

        print(f"\n{'='*50}")
        print(f"📂 DLT FILE ANALYSIS")
        print(f"   {file_path}")
        print(f"{'='*50}")

        start_time = datetime.now()

        # Parse
        print("[1/4] Parsing messages...")
        messages = self._load_file(file_path)
        print(f"      Total: {len(messages)}")

        # Statistics
        print("[2/4] Computing statistics...")
        stats = self._compute_stats(messages)
        self._print_stats(stats)

        # Group errors
        print("[3/5] Grouping error sequences...")
        groups = self._group_errors(messages)
        print(f"      Groups: {len(groups)}")

        # Window preprocessing + anomaly scan
        print("[4/5] Window preprocessing and anomaly scan...")
        windows = self._build_time_windows(messages)
        anomalous_windows = []
        for idx, window_msgs in enumerate(windows, 1):
            summary = self._window_summary_from_messages(
                window_msgs, idx
            )
            anomalies = self._detect_window_anomalies(summary)
            if anomalies:
                summary["anomalies"] = anomalies
                anomalous_windows.append(summary)
        print(
            f"      Windows: {len(windows)} | "
            f"Anomalous: {len(anomalous_windows)}"
        )

        # LLM analysis
        print("[5/5] LLM analysis...")
        llm_results = []
        if deep_analysis and groups:
            llm_results = self._analyze_groups(
                groups[:5], stats
            )

        window_analyses = []
        if deep_analysis and anomalous_windows:
            for summary in anomalous_windows[:5]:
                window_analyses.append(
                    self.analyze_window(summary)
                )

        elapsed = (datetime.now() - start_time).total_seconds()

        report = {
            "file":             file_path,
            "timestamp":        datetime.now().isoformat(),
            "elapsed_s":        round(elapsed, 2),
            "statistics":       stats,
            "error_groups":     len(groups),
            "llm_analyses":     llm_results,
            "windows_total":    len(windows),
            "anomalous_windows": len(anomalous_windows),
            "window_analyses":  window_analyses,
            "recommendations":  self._recommendations(
                stats, llm_results
            )
        }

        self._print_report(report)
        return report

    # ── LIVE ANALYSIS ─────────────────────────────

    def analyze_live_batch(self,
                            messages: List[DLTMessage]
                            ) -> Optional[Dict]:
        """Analyze a batch of live DLT messages"""
        if not messages:
            return None

        criticals = [m for m in messages if m.is_critical]
        errors    = [m for m in messages if m.is_error
                     and not m.is_critical]
        with_dtcs = [m for m in messages if m.dtcs]

        if not (criticals or errors or with_dtcs):
            return None

        context = self.ctx_builder.build_dlt_context(
            messages,
            priority_levels=["FATAL", "ERROR", "WARN"]
        )

        level_str = "CRITICAL" if criticals else "ERROR"
        question  = (
            f"Analyze these live DLT messages "
            f"({len(criticals)} FATAL, {len(errors)} ERROR). "
            f"Identify root cause and required action."
        )

        result = self.llm.infer(
            question, context, max_tokens=300
        )

        dtcs_found = list(set(
            dtc for m in with_dtcs for dtc in m.dtcs
        ))

        return {
            "timestamp":     datetime.now().isoformat(),
            "msg_count":     len(messages),
            "critical_count":len(criticals),
            "error_count":   len(errors),
            "dtcs_found":    dtcs_found,
            "analysis":      result.get("text", ""),
            "response_time": result.get("time", 0),
            "severity":      level_str,
            "anomaly_category": "content",
            "anomaly_score": 0.5,
            "baseline_context": "unknown",
            "detection_latency_ms": 0.0
        }

    def analyze_window(self,
                       window_summary: Dict,
                       deep_analysis: bool = False) -> Dict:
        """Analyze a preprocessed DLT time window."""
        context = self.ctx_builder.build_window_context(
            window_summary
        )
        question = (
            "Analyze this DLT window summary. "
            "Classify anomaly categories "
            "(sequence/frequency/timing/content/absence), "
            "identify root cause, and provide action."
        )
        result = self.llm.infer(
            question, context, max_tokens=350
        )

        return {
            "timestamp": datetime.now().isoformat(),
            "window_start": window_summary.get("window_start"),
            "window_end": window_summary.get("window_end"),
            "severity": window_summary.get("severity", "LOW"),
            "baseline_context": window_summary.get(
                "baseline_context", "unknown"
            ),
            "anomalies": window_summary.get("anomalies", []),
            "detection_latency_ms": window_summary.get(
                "detection_latency_ms", 0.0
            ),
            "analysis": result.get("text", ""),
            "response_time": result.get("time", 0),
            "success": result.get("success", False)
        }

    def _build_time_windows(self,
                            messages: List[DLTMessage]) -> List[List[DLTMessage]]:
        """Split messages into fixed temporal windows for offline analysis."""
        return build_time_windows(
            messages,
            window_ms=cfg.DLT_WINDOW_MS,
            min_window_ms=cfg.DLT_WINDOW_MIN_MS,
            max_window_ms=cfg.DLT_WINDOW_MAX_MS,
        )

    def _window_summary_from_messages(self,
                                      messages: List[DLTMessage],
                                      index: int) -> Dict:
        """Build a summary object consumed by analyze_window()."""
        return summarize_window(
            messages,
            index=index,
            baseline_context="unknown",
        )

    def _detect_window_anomalies(self, window: Dict) -> List[Dict]:
        """Lightweight anomaly categories for offline windows."""
        return detect_window_anomalies(window, cfg.DLT_WINDOW_MS)

    # ── INTERNAL ──────────────────────────────────

    def _load_file(self,
                    file_path: str) -> List[DLTMessage]:
        """Load DLT file (binary or text)"""
        messages = []
        if file_path.endswith(".dlt"):
            for msg in self.binary_parser.parse_file(
                file_path,
                filter_levels=[
                    "FATAL", "ERROR", "WARN", "INFO"
                ]
            ):
                messages.append(msg)
        else:
            messages = self.text_parser.parse_file(
                file_path, filter_errors_only=False
            )
        return messages

    def _compute_stats(self,
                        messages: List[DLTMessage]) -> Dict:
        """Compute log statistics"""
        from collections import defaultdict

        stats = {
            "total":      len(messages),
            "by_level":   defaultdict(int),
            "by_app":     defaultdict(int),
            "by_ecu":     defaultdict(int),
            "dtcs":       set(),
            "fatals":     [],
            "errors":     [],
            "time_range": {}
        }

        for msg in messages:
            stats["by_level"][msg.log_level] += 1
            stats["by_app"][msg.app_id]      += 1
            stats["by_ecu"][msg.ecu_id]      += 1
            stats["dtcs"].update(msg.dtcs)
            if msg.is_critical:
                stats["fatals"].append(msg)
            elif msg.is_error:
                stats["errors"].append(msg)

        if messages:
            stats["time_range"] = {
                "start":    messages[0].timestamp.isoformat(),
                "end":      messages[-1].timestamp.isoformat(),
                "duration": (
                    messages[-1].timestamp -
                    messages[0].timestamp
                ).total_seconds() / 60
            }

        stats["dtcs"]     = list(stats["dtcs"])
        stats["by_level"] = dict(stats["by_level"])
        stats["by_app"]   = dict(stats["by_app"])
        stats["by_ecu"]   = dict(stats["by_ecu"])
        return stats

    def _group_errors(self,
                       messages: List[DLTMessage],
                       window_s: int = 30
                       ) -> List[List[DLTMessage]]:
        """Group errors within time windows"""
        error_msgs = [
            m for m in messages
            if m.is_error or m.is_critical or m.dtcs
        ]
        if not error_msgs:
            return []

        groups  = []
        current = [error_msgs[0]]

        for msg in error_msgs[1:]:
            diff = (
                msg.timestamp - current[-1].timestamp
            ).total_seconds()
            if diff <= window_s:
                current.append(msg)
            else:
                groups.append(current)
                current = [msg]
        if current:
            groups.append(current)

        groups.sort(
            key=lambda g: sum(
                1 for m in g if m.is_critical
            ),
            reverse=True
        )
        return groups

    def _analyze_groups(self,
                         groups: List[List[DLTMessage]],
                         stats: Dict) -> List[Dict]:
        """LLM analysis of error groups"""
        results = []

        for i, group in enumerate(groups):
            print(f"\n   Section {i+1}/{len(groups)}: "
                  f"{len(group)} messages")

            dtcs    = list(set(
                dtc for m in group for dtc in m.dtcs
            ))
            apps    = list(set(m.app_id for m in group))
            context = self.ctx_builder.build_dlt_context(
                group, priority_levels=[
                    "FATAL", "ERROR", "WARN"
                ]
            )

            dtc_str = (
                f"DTCs: {', '.join(dtcs)}"
                if dtcs else "No DTCs"
            )
            fatals  = sum(1 for m in group if m.is_critical)

            question = (
                f"Analyze DLT log section from "
                f"ECU apps {', '.join(apps)}. "
                f"{dtc_str}. "
                f"{fatals} FATAL messages. "
                f"Provide root cause, failure sequence, "
                f"and corrective action."
            )

            result = self.llm.infer(
                question, context, max_tokens=450
            )

            print(f"   ✅ [{result.get('time',0)}s | "
                  f"{result.get('tok_per_sec',0)} tok/s]")

            results.append({
                "section":       i + 1,
                "start_time":    group[0].timestamp.isoformat(),
                "dtcs":          dtcs,
                "apps":          apps,
                "fatal_count":   fatals,
                "error_count":   len(group),
                "analysis":      result.get("text", ""),
                "response_time": result.get("time", 0),
                "success":       result.get("success", False)
            })

        return results

    def _recommendations(self,
                          stats: Dict,
                          llm_results: List[Dict]
                          ) -> List[str]:
        """Generate actionable recommendations"""
        recs = []

        dtcs = stats.get("dtcs", [])
        if dtcs:
            recs.append(
                f"Address fault codes: {', '.join(dtcs)}"
            )

        fatals = stats.get("fatals", [])
        if fatals:
            apps = list(set(m.app_id for m in fatals))
            recs.append(
                f"CRITICAL: ECU apps {apps} logged "
                f"FATAL errors — immediate inspection required"
            )

        return recs

    def _print_stats(self, stats: Dict):
        print(f"      Total    : {stats['total']:,}")
        print(f"      FATAL    : {len(stats.get('fatals',[]))}")
        print(f"      ERROR    : {len(stats.get('errors',[]))}")
        print(f"      DTCs     : {stats.get('dtcs', [])}")
        if stats.get("time_range"):
            dur = stats["time_range"].get("duration", 0)
            print(f"      Duration : {dur:.1f} min")

    def _print_report(self, report: Dict):
        print(f"\n{'='*50}")
        print("📋 ANALYSIS REPORT")
        print(f"{'='*50}")
        print(f"DTCs Found  : {report['statistics']['dtcs']}")
        print(f"Elapsed     : {report['elapsed_s']}s")
        print(
            f"Windows     : {report.get('windows_total', 0)} | "
            f"Anomalous: {report.get('anomalous_windows', 0)}"
        )

        for r in report.get("llm_analyses", []):
            print(f"\n── Section {r['section']} ──────────")
            print(f"Time   : {r['start_time'][:19]}")
            print(f"DTCs   : {r['dtcs']}")
            print(f"Apps   : {r['apps']}")
            print(f"Analysis:")
            print(f"  {r['analysis']}")

        for w in report.get("window_analyses", []):
            print(f"\n── Window {w.get('window_start', '')[:19]} ─────")
            print(f"Severity : {w.get('severity')} ")
            print(f"Anoms    : {len(w.get('anomalies', []))}")
            print(f"Analysis:")
            print(f"  {w.get('analysis', '')}")

        print(f"\n📌 Recommendations:")
        for i, rec in enumerate(
            report.get("recommendations", []), 1
        ):
            print(f"  {i}. {rec}")
