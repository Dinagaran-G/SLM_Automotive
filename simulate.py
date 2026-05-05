"""
simulate.py
Main simulation entry point.
Run complete automotive system without any hardware.

Usage:
  python simulate.py                    # Interactive mode
  python simulate.py --test             # Run all tests
  python simulate.py --scenario all     # All scenarios
  python simulate.py --dlt overheating  # Generate DLT logs
  python simulate.py --dtc P0301        # Analyze DTC
"""

import argparse
import sys
import time
import os
import logging
from datetime import datetime

# Setup logging
os.makedirs("./logs", exist_ok=True)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("./logs/simulation.log"),
    ]
)

from simulation.vehicle_simulator import (
    VehicleSimulator, SCENARIOS
)
from simulation.dlt_generator import DLTGenerator
from simulation.mock_llm import MockLLMEngine
from simulation.scenario_runner import ScenarioRunner
from engine.rule_engine import RuleEngine
from engine.context_builder import ContextBuilder
from analysis.dtc_analyzer import DTCAnalyzer
from analysis.dlt_analyzer import DLTAnalyzer
from interface.dashboard import Dashboard


def print_banner():
    print("\n" + "═" * 58)
    print("  🚗 AUTOMOTIVE SLM — SIMULATION MODE")
    print("  No hardware required | Mock LLM enabled")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("═" * 58)


def run_interactive_simulation():
    """Full interactive simulation with mock LLM"""

    print_banner()

    # Initialize components
    simulator   = VehicleSimulator("normal_city")
    dlt_gen     = DLTGenerator()
    llm         = MockLLMEngine(
        simulate_delay=True,
        min_delay=0.3,
        max_delay=1.5
    )
    rules       = RuleEngine()
    ctx_builder = ContextBuilder()
    dtc_anal    = DTCAnalyzer(llm)
    dlt_anal    = DLTAnalyzer(llm)
    dashboard   = Dashboard()

    print("\n✅ Simulation Ready!")
    print("   Using: MockLLM (instant responses)")
    print("   OBD:   Simulated vehicle sensors")
    print("   DLT:   Generated log files")

    print("\n📖 SIMULATION COMMANDS:")
    print("  scenario <name>    - Switch scenario")
    print("  scenarios          - List all scenarios")
    print("  status             - Current sensor readings")
    print("  dtc <P0301>        - Analyze DTC code")
    print("  inject <P0301>     - Inject fault")
    print("  dlt <scenario>     - Generate & analyze DLT")
    print("  autorun            - Auto-run all scenarios")
    print("  test               - Run test suite")
    print("  quit               - Exit")
    print("  Or ask any question!\n")

    # Start background simulation display
    tick = 0

    while True:
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            print("\n\n👋 Simulation ended.")
            break

        if not user_input:
            continue

        parts = user_input.lower().split()
        cmd   = parts[0] if parts else ""

        # ── COMMANDS ──────────────────────────────

        if cmd == "quit":
            print("👋 Goodbye!")
            break

        elif cmd == "scenarios":
            print("\n📋 AVAILABLE SCENARIOS:")
            print("─" * 50)
            scenarios = simulator.get_scenario_list()
            for sc in scenarios:
                icon = {
                    "NORMAL":   "✅",
                    "WARNING":  "⚠️ ",
                    "CRITICAL": "⛔",
                    "FAULT":    "🔴"
                }.get(sc["alert_level"], "ℹ️ ")
                print(
                    f"  {icon} {sc['key']:<25} "
                    f"{sc['name']}"
                )
                if sc["dtcs"]:
                    print(f"     DTCs: {', '.join(sc['dtcs'])}")

        elif cmd == "scenario" and len(parts) > 1:
            scenario_name = parts[1]
            if simulator.set_scenario(scenario_name):
                sc = SCENARIOS[scenario_name]
                print(
                    f"\n✅ Scenario: {sc.name}\n"
                    f"   {sc.description}\n"
                    f"   Alert Level: {sc.alert_level}"
                )
                if sc.dtcs:
                    print(f"   DTCs: {', '.join(sc.dtcs)}")
            else:
                print(f"❌ Unknown scenario: {scenario_name}")
                print("   Use 'scenarios' to list all")

        elif cmd == "status":
            # Read and display current sensors
            reading = simulator.read_sensors()
            print(f"\n📊 SIMULATED VEHICLE STATUS")
            print(f"   Scenario: {reading.get('scenario', '?')}")
            print("─" * 45)

            display = [
                ("RPM",          "rpm",             ""),
                ("Speed",        "speed_kmh",       "km/h"),
                ("Coolant",      "coolant_temp",     "°C"),
                ("Oil Pressure", "oil_pressure",     "PSI"),
                ("Battery",      "battery_voltage",  "V"),
                ("Fuel",         "fuel_level_pct",   "%"),
                ("Engine Load",  "engine_load",      "%"),
            ]

            for label, key, unit in display:
                val = reading.get(key)
                if val is not None:
                    print(
                        f"  {label:<15}: "
                        f"{val:>8.1f} {unit}"
                    )

            dtcs = reading.get("active_dtcs", [])
            if dtcs:
                print(f"\n  🔴 Active DTCs: {', '.join(dtcs)}")
            else:
                print(f"\n  ✅ No Active DTCs")

            alert = reading.get("alert_level", "NORMAL")
            icons = {
                "CRITICAL": "⛔",
                "WARNING":  "⚠️ ",
                "FAULT":    "🔴",
                "NORMAL":   "✅"
            }
            print(f"  {icons.get(alert,'')} Status: {alert}")

            # Run rule checks
            alerts = rules.check_sensors(reading)
            if alerts:
                print(f"\n  Rule Engine Alerts:")
                for a in alerts:
                    print(f"  [{a.level}] {a.message}")

        elif cmd == "dtc" and len(parts) > 1:
            code = parts[1].upper()
            print(f"\n🔍 Analyzing {code}...")
            result = dtc_anal.analyze(code, use_llm=True)

            print(f"\n{'─'*45}")
            print(f"📋 {code}: {result.get('name', 'Unknown')}")
            print(f"{'─'*45}")
            print(f"System   : {result.get('system', '?')}")
            print(f"Severity : {result.get('severity', '?')}")
            print(f"Drive OK : "
                  f"{'Yes' if result.get('safe_to_drive') else 'No'}")
            print(f"Cost     : {result.get('cost_range', '?')}")

            if result.get("llm_analysis"):
                print(f"\nAnalysis:\n{result['llm_analysis']}")
            print(
                f"\n[⏱️ {result.get('analysis_time_s', 0)}s]"
            )

        elif cmd == "inject" and len(parts) > 1:
            code = parts[1].upper()
            simulator.inject_fault(code)
            print(f"\n⚡ Fault injected: {code}")
            print(f"   Next 'status' will show this fault")

        elif cmd == "dlt" and len(parts) > 1:
            scenario = parts[1]
            print(f"\n📂 Generating DLT log: {scenario}...")

            if scenario == "normal":
                log_file = dlt_gen.generate_normal_log(
                    3, f"./logs/sim_{scenario}.txt"
                )
            elif scenario in [
                "overheating", "fuel_failure",
                "abs_failure", "battery_failure",
                "transmission", "multi_fault", "misfire"
            ]:
                log_file = dlt_gen.generate_fault_log(
                    scenario,
                    f"./logs/sim_{scenario}.txt"
                )
            elif scenario == "complex":
                log_file = dlt_gen.generate_complex_log(
                    f"./logs/sim_complex.txt"
                )
            else:
                print(f"❌ Unknown DLT scenario: {scenario}")
                print(
                    "   Available: normal, overheating, "
                    "fuel_failure, abs_failure,\n"
                    "   battery_failure, transmission, "
                    "multi_fault, misfire, complex"
                )
                continue

            print(f"\n🔍 Analyzing: {log_file}")
            result = dlt_anal.analyze_file(
                log_file, deep_analysis=True
            )

        elif cmd == "autorun":
            print("\n🔄 AUTO-RUNNING ALL SCENARIOS")
            print("─" * 45)

            for sc_key, sc in list(SCENARIOS.items())[:5]:
                simulator.set_scenario(sc_key)
                print(
                    f"\n  ▶ {sc.name} "
                    f"[{sc.alert_level}]"
                )

                reading = simulator.read_sensors()
                alerts  = rules.check_sensors(reading)
                dtc_al  = rules.check_dtcs(
                    reading.get("active_dtcs", [])
                )
                all_al  = alerts + dtc_al

                if all_al:
                    worst = rules.get_worst_level(all_al)
                    print(f"    Alerts: {len(all_al)} | {worst}")

                    if worst in ["CRITICAL", "HIGH"]:
                        ctx    = ctx_builder.build_sensor_context(
                            reading
                        )
                        result = llm.infer(
                            f"Alert: {all_al[0].message}. "
                            f"What should driver do?",
                            ctx,
                            max_tokens=150
                        )
                        print(
                            f"    AutoDiag: "
                            f"{result['text'][:150]}"
                        )
                else:
                    print("    Status: Normal")

                time.sleep(0.3)

        elif cmd == "test":
            runner = ScenarioRunner(use_mock_llm=True)
            runner.run_all_tests()

        else:
            # General Q&A
            print("AutoDiag: Analyzing...", end="\r")
            reading = simulator.read_sensors()
            context = ctx_builder.build_sensor_context(
                reading
            )
            result = llm.infer(user_input, context)
            print(
                f"AutoDiag: {result.get('text', '')}"
            )
            print(
                f"[⏱️ {result.get('time', 0)}s | "
                f"🔥 {result.get('tok_per_sec', 0)} tok/s | "
                f"Mode: SIMULATION]"
            )


def run_tests():
    """Run automated test suite"""
    runner = ScenarioRunner(use_mock_llm=True)
    results = runner.run_all_tests()
    return results


def run_scenario_demo(scenario: str = "all"):
    """Demo specific scenario or all"""
    print_banner()

    simulator = VehicleSimulator()
    llm       = MockLLMEngine(simulate_delay=False)
    rules     = RuleEngine()
    ctx       = ContextBuilder()
    dtc_anal  = DTCAnalyzer(llm)

    if scenario == "all":
        scenarios_to_run = list(SCENARIOS.keys())
    else:
        scenarios_to_run = [scenario]

    for sc_key in scenarios_to_run:
        if sc_key not in SCENARIOS:
            print(f"❌ Unknown scenario: {sc_key}")
            continue

        simulator.set_scenario(sc_key)
        sc_obj = SCENARIOS[sc_key]

        print(f"\n{'═'*50}")
        print(f"  SCENARIO: {sc_obj.name}")
        print(f"  {sc_obj.description}")
        print(f"  Alert Level: {sc_obj.alert_level}")
        print("═"*50)

        reading = simulator.read_sensors()

        print("\nSENSOR READINGS:")
        for k, v in reading.items():
            if k not in ["timestamp", "scenario",
                          "tick", "alert_level",
                          "active_dtcs"]:
                if v is not None:
                    print(f"  {k:<20}: {v:.1f}")

        if sc_obj.dtcs:
            print(f"\nACTIVE DTCs: {', '.join(sc_obj.dtcs)}")
            for code in sc_obj.dtcs:
                result = dtc_anal.analyze(
                    code, use_llm=False
                )
                print(
                    f"  {code}: "
                    f"{result.get('name', '?')} "
                    f"[{result.get('severity', '?')}]"
                )

        alerts = rules.check_sensors(reading)
        if alerts:
            print(f"\nRULE ENGINE ALERTS:")
            for a in alerts:
                print(f"  [{a.level}] {a.message}")

            if alerts:
                context = ctx.build_sensor_context(reading)
                llm_result = llm.infer(
                    f"Scenario: {sc_obj.name}. "
                    f"Alerts: {alerts[0].message}. "
                    f"What should the driver do?",
                    context,
                    max_tokens=200
                )
                print(f"\nLLM RESPONSE:")
                print(f"  {llm_result.get('text', '')}")

        time.sleep(0.2)


def generate_dlt_files():
    """Generate all DLT test files"""
    print_banner()
    print("\n📂 Generating DLT test files...")
    gen   = DLTGenerator()
    files = gen.generate_all_scenarios()
    print(f"\n✅ Generated {len(files)} files in ./logs/")
    for f in files:
        size = os.path.getsize(f) / 1024
        print(f"  {f} ({size:.1f}KB)")


# ── MAIN ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Automotive SLM Simulation"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run automated test suite"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        help="Run specific scenario demo (or 'all')"
    )
    parser.add_argument(
        "--dlt",
        action="store_true",
        help="Generate all DLT test files"
    )
    parser.add_argument(
        "--dtc",
        type=str,
        default=None,
        help="Analyze specific DTC code"
    )

    args = parser.parse_args()

    if args.test:
        run_tests()

    elif args.scenario:
        run_scenario_demo(args.scenario)

    elif args.dlt:
        generate_dlt_files()

    elif args.dtc:
        print_banner()
        llm    = MockLLMEngine(simulate_delay=False)
        dtc_an = DTCAnalyzer(llm)
        result = dtc_an.analyze(
            args.dtc.upper(), use_llm=True
        )
        print(f"\n📋 {args.dtc.upper()} Analysis:")
        print(result.get("llm_analysis", "No analysis"))

    else:
        # Default: interactive simulation
        run_interactive_simulation()


if __name__ == "__main__":
    main()
