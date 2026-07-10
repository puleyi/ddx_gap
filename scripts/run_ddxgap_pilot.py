from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ddxgap.controller import DDxGapController
from ddxgap.llm_utils import OpenAICompatibleClient
from ddxgap.patient_simulator import EvidenceGroundedPatientSimulator
from ddxgap.schemas import CaseSpec, DoctorAction


def load_cases(path: Path) -> list[CaseSpec]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        cases: list[CaseSpec] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    cases.append(CaseSpec.from_dict(json.loads(line)))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
        return cases

    if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        return [CaseSpec.from_dict(item) for item in payload["cases"]]
    if isinstance(payload, list):
        return [CaseSpec.from_dict(item) for item in payload]
    if isinstance(payload, dict):
        return [CaseSpec.from_dict(payload)]
    raise ValueError(f"Unsupported cases file format: {path}")


def run_pilot(
    cases: list[CaseSpec],
    output_path: Path,
    scoring_mode: str = "mock",
    max_turns: int = 8,
) -> tuple[list[dict], list[dict], dict]:
    llm_client = OpenAICompatibleClient.from_env() if scoring_mode == "llm" else None
    controller = DDxGapController(
        llm_client=llm_client,
        use_llm_mapping=scoring_mode == "llm",
    )
    simulator = EvidenceGroundedPatientSimulator(llm_client=llm_client)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_results: list[dict] = []
    case_summaries: list[dict] = []

    with output_path.open("w", encoding="utf-8") as handle:
        for case in cases:
            accumulated = [case.initial_info]
            acquired_evidence_ids: list[str] = []
            asked_actions: list[dict] = []
            gold_in_ddx_any_turn = False
            final_result: dict | None = None

            for turn_id in range(1, max_turns + 1):
                result_obj = controller.evaluate_turn(
                    case=case,
                    turn_id=turn_id,
                    accumulated_evidence=accumulated,
                    asked_actions=asked_actions,
                    acquired_evidence_ids=acquired_evidence_ids,
                    generate_action=turn_id < max_turns,
                )
                result = result_obj.to_dict()
                gold_in_ddx_any_turn = gold_in_ddx_any_turn or _gold_in_ddx(
                    case.gold_diagnosis,
                    result["active_ddx"],
                )

                if result["stop_decision"]:
                    result["final_diagnosis"] = result["top_diagnosis"]
                    result["final_answer_correct"] = _diagnosis_match(
                        result["final_diagnosis"],
                        case.gold_diagnosis,
                    )
                    result["stopped_by"] = "self_check"
                    final_result = result
                    all_results.append(result)
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    break

                if turn_id == max_turns:
                    result["final_diagnosis"] = result["top_diagnosis"]
                    result["final_answer_correct"] = _diagnosis_match(
                        result["final_diagnosis"],
                        case.gold_diagnosis,
                    )
                    result["stopped_by"] = "max_turns"
                    result["stop_reason"] = (
                        result["stop_reason"] + f" Forced stop at max_turns={max_turns}."
                    )
                    final_result = result
                    all_results.append(result)
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                    break

                doctor_action = DoctorAction.from_dict(result["doctor_action"])
                simulator_result = simulator.respond(
                    doctor_action=doctor_action,
                    evidence_pool=case.evidence_pool,
                    acquired_evidence_ids=acquired_evidence_ids,
                )
                asked_actions.append(doctor_action.to_dict())
                if simulator_result.matched:
                    acquired_evidence_ids.extend(simulator_result.matched_evidence_ids)
                    accumulated.append(simulator_result.patient_response)

                result["patient_response"] = simulator_result.patient_response
                result["matched_evidence_ids"] = simulator_result.matched_evidence_ids
                result["acquired_evidence_ids"] = list(acquired_evidence_ids)
                result["asked_actions"] = list(asked_actions)
                all_results.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")

            if final_result is None:
                continue
            case_summaries.append(
                {
                    "case_id": case.case_id,
                    "gold_diagnosis": case.gold_diagnosis,
                    "final_diagnosis": final_result["final_diagnosis"],
                    "final_correct": final_result["final_answer_correct"],
                    "gold_in_ddx_any_turn": gold_in_ddx_any_turn,
                    "stopping_turn": final_result["turn_id"],
                    "stopped_by": final_result["stopped_by"],
                }
            )

    return all_results, case_summaries, _compute_metrics(case_summaries)


def print_summary(results: list[dict], case_summaries: list[dict], metrics: dict) -> None:
    print(f"wrote {len(results)} turn results")
    for summary in case_summaries:
        print(
            f"case_id={summary['case_id']} gold_diagnosis={summary['gold_diagnosis']} "
            f"final_diagnosis={summary['final_diagnosis']} "
            f"final_correct={summary['final_correct']} "
            f"gold_in_ddx_any_turn={summary['gold_in_ddx_any_turn']} "
            f"stopping_turn={summary['stopping_turn']} "
            f"stopped_by={summary['stopped_by']}"
        )
    print(
        "metrics: "
        f"final_diagnosis_accuracy={metrics['final_diagnosis_accuracy']:.3f} "
        f"gold_in_ddx_rate={metrics['gold_in_ddx_rate']:.3f} "
        f"average_turns={metrics['average_turns']:.2f} "
        f"early_stop_wrong_rate={metrics['early_stop_wrong_rate']:.3f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the minimal DDxGap stopping-controller pilot."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "data" / "ddxgap_pilot_cases.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "ddxgap_pilot_results.jsonl",
    )
    parser.add_argument(
        "--scoring-mode",
        choices=["mock", "llm"],
        default="mock",
        help="mock uses deterministic rule scoring; llm uses an OpenAI-compatible API when OPENAI_API_KEY is set.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=8,
        help="Maximum closed-loop turns per case.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = load_cases(args.cases)
    results, case_summaries, metrics = run_pilot(
        cases,
        args.output,
        scoring_mode=args.scoring_mode,
        max_turns=args.max_turns,
    )
    print_summary(results, case_summaries, metrics)
    print(f"results: {args.output}")

def _normalize_diagnosis(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _diagnosis_match(predicted: str, gold: str) -> bool:
    return _normalize_diagnosis(predicted) == _normalize_diagnosis(gold)


def _gold_in_ddx(gold: str, active_ddx: list[dict]) -> bool:
    return any(_diagnosis_match(str(item["diagnosis"]), gold) for item in active_ddx)


def _compute_metrics(case_summaries: list[dict]) -> dict:
    if not case_summaries:
        return {
            "final_diagnosis_accuracy": 0.0,
            "gold_in_ddx_rate": 0.0,
            "average_turns": 0.0,
            "early_stop_wrong_rate": 0.0,
        }

    total = len(case_summaries)
    correct = sum(1 for item in case_summaries if item["final_correct"])
    gold_in_ddx = sum(1 for item in case_summaries if item["gold_in_ddx_any_turn"])
    average_turns = sum(int(item["stopping_turn"]) for item in case_summaries) / total
    early_wrong = sum(
        1
        for item in case_summaries
        if int(item["stopping_turn"]) <= 2 and not item["final_correct"]
    )
    return {
        "final_diagnosis_accuracy": correct / total,
        "gold_in_ddx_rate": gold_in_ddx / total,
        "average_turns": average_turns,
        "early_stop_wrong_rate": early_wrong / total,
    }


if __name__ == "__main__":
    main()
