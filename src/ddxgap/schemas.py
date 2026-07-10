from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DDxItem:
    diagnosis: str
    must_not_miss: bool = False
    brief_reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DDxItem":
        return cls(
            diagnosis=str(data["diagnosis"]),
            must_not_miss=bool(data.get("must_not_miss", False)),
            brief_reason=(
                str(data["brief_reason"]) if data.get("brief_reason") is not None else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "diagnosis": self.diagnosis,
            "must_not_miss": self.must_not_miss,
        }
        if self.brief_reason is not None:
            result["brief_reason"] = self.brief_reason
        return result


@dataclass(frozen=True)
class EvidencePoolItem:
    evidence_id: str
    patient_response: str
    category: str
    access_type: str
    trigger_intents: list[str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidencePoolItem":
        return cls(
            evidence_id=str(data["evidence_id"]),
            patient_response=str(data["patient_response"]),
            category=str(data.get("category", "")),
            access_type=str(data.get("access_type", "")),
            trigger_intents=[str(item) for item in data.get("trigger_intents", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "patient_response": self.patient_response,
            "category": self.category,
            "access_type": self.access_type,
            "trigger_intents": self.trigger_intents,
        }


@dataclass(frozen=True)
class DoctorAction:
    action_type: str
    action: str
    rationale: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DoctorAction":
        return cls(
            action_type=str(data["action_type"]),
            action=str(data["action"]),
            rationale=str(data["rationale"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "action": self.action,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class PatientSimulatorResult:
    matched: bool
    matched_evidence_ids: list[str]
    patient_response: str
    unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "matched": self.matched,
            "matched_evidence_ids": self.matched_evidence_ids,
            "patient_response": self.patient_response,
        }
        if self.unavailable_reason is not None:
            result["unavailable_reason"] = self.unavailable_reason
        return result


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    initial_info: str
    gold_diagnosis: str
    active_ddx: list[DDxItem]
    evidence_pool: list[EvidencePoolItem]
    evidence_shards: list[str]
    key_support_evidence: dict[str, list[str]]
    key_differentiating_evidence: list[str]
    must_not_miss_ddx: list[str]
    key_exclusion_evidence: dict[str, list[str]]
    gold_stop_condition: dict[str, Any]
    question_stem: dict[str, Any] | None = None
    critical_unexplained_evidence: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaseSpec":
        initial_info = data.get("initial_info")
        if initial_info is None and "initial_disclosure" in data:
            initial_info = " ".join(
                _patient_response(item) for item in data["initial_disclosure"]
            )

        evidence_shards = data.get("evidence_shards")
        evidence_pool = [
            EvidencePoolItem.from_dict(item)
            for item in sorted(
                data.get("evidence_pool", []),
                key=lambda item: _evidence_sort_key(str(item.get("evidence_id", ""))),
            )
        ]
        if evidence_shards is None and "evidence_pool" in data:
            evidence_shards = [item.patient_response for item in evidence_pool]

        return cls(
            case_id=str(data["case_id"]),
            initial_info=str(initial_info),
            gold_diagnosis=str(data["gold_diagnosis"]),
            active_ddx=[
                DDxItem.from_dict(item) for item in data.get("active_ddx", [])
            ],
            evidence_pool=evidence_pool,
            evidence_shards=[str(item) for item in evidence_shards or []],
            key_support_evidence={
                str(k): [str(v) for v in values]
                for k, values in data.get("key_support_evidence", {}).items()
            },
            key_differentiating_evidence=[
                str(item) for item in data.get("key_differentiating_evidence", [])
            ],
            must_not_miss_ddx=[str(item) for item in data.get("must_not_miss_ddx", [])],
            key_exclusion_evidence={
                str(k): [str(v) for v in values]
                for k, values in data.get("key_exclusion_evidence", {}).items()
            },
            gold_stop_condition=dict(data.get("gold_stop_condition", {})),
            question_stem=(
                dict(data["question_stem"]) if isinstance(data.get("question_stem"), dict) else None
            ),
            critical_unexplained_evidence=[
                str(item) for item in data.get("critical_unexplained_evidence", [])
            ],
        )


def _patient_response(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("patient_response", ""))
    return str(item)


def _evidence_sort_key(evidence_id: str) -> tuple[str, int, str]:
    prefix = evidence_id.rstrip("0123456789")
    suffix = evidence_id[len(prefix):]
    number = int(suffix) if suffix else -1
    return (prefix, number, evidence_id)


@dataclass(frozen=True)
class EvidenceMapping:
    diagnosis: str
    support: int
    contradiction: int
    coverage: int
    missing_key_evidence: list[str]
    risk_excluded: bool
    score: int
    must_not_miss: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis,
            "support": self.support,
            "contradiction": self.contradiction,
            "coverage": self.coverage,
            "missing_key_evidence": self.missing_key_evidence,
            "risk_excluded": self.risk_excluded,
            "score": self.score,
            "must_not_miss": self.must_not_miss,
        }


@dataclass(frozen=True)
class EvidenceLedger:
    diagnosis: str
    must_not_miss: bool
    matched_supporting_evidence: list[str]
    missing_key_evidence: list[str]
    matched_contradictory_evidence: list[str]
    unresolved_risk: list[str]
    unexplained_or_conflicting_evidence: list[str]
    raw_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis,
            "must_not_miss": self.must_not_miss,
            "matched_supporting_evidence": self.matched_supporting_evidence,
            "missing_key_evidence": self.missing_key_evidence,
            "matched_contradictory_evidence": self.matched_contradictory_evidence,
            "unresolved_risk": self.unresolved_risk,
            "unexplained_or_conflicting_evidence": self.unexplained_or_conflicting_evidence,
            "raw_score": self.raw_score,
        }


@dataclass(frozen=True)
class DiagnosticClosureResult:
    top_diagnosis: str
    top_support_score: int
    differential_clarity_score: int
    risk_exclusion_score: int
    unexplained_evidence_score: int
    ddx_gap_score: float
    stop_decision: bool
    stop_reason: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiagnosticClosureResult":
        return cls(
            top_diagnosis=str(data["top_diagnosis"]),
            top_support_score=int(data["top_support_score"]),
            differential_clarity_score=int(data["differential_clarity_score"]),
            risk_exclusion_score=int(data["risk_exclusion_score"]),
            unexplained_evidence_score=int(data["unexplained_evidence_score"]),
            ddx_gap_score=float(data["ddx_gap_score"]),
            stop_decision=bool(data["stop_decision"]),
            stop_reason=str(data["stop_reason"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_diagnosis": self.top_diagnosis,
            "top_support_score": self.top_support_score,
            "differential_clarity_score": self.differential_clarity_score,
            "risk_exclusion_score": self.risk_exclusion_score,
            "unexplained_evidence_score": self.unexplained_evidence_score,
            "ddx_gap_score": self.ddx_gap_score,
            "stop_decision": self.stop_decision,
            "stop_reason": self.stop_reason,
        }


@dataclass(frozen=True)
class TurnResult:
    case_id: str
    turn_id: int
    accumulated_evidence: list[str]
    active_ddx: list[dict[str, Any]]
    evidence_mapping: list[dict[str, Any]]
    evidence_ledgers: list[dict[str, Any]]
    top_diagnosis: str
    top_support_score: int
    differential_clarity_score: int
    risk_exclusion_score: int
    unexplained_evidence_score: int
    ddx_gap_score: float
    TopMissing: int
    AltAmbiguity: int
    RiskUnexcluded: int
    DDxGap: int
    stop_decision: bool
    stop_reason: str
    doctor_action: dict[str, Any] | None = None
    patient_response: str | None = None
    matched_evidence_ids: list[str] = field(default_factory=list)
    acquired_evidence_ids: list[str] = field(default_factory=list)
    asked_actions: list[dict[str, Any]] = field(default_factory=list)
    final_diagnosis: str | None = None
    final_answer_correct: bool | None = None
    stopped_by: str | None = None
    critical_unexplained_evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "turn_id": self.turn_id,
            "accumulated_evidence": self.accumulated_evidence,
            "active_ddx": self.active_ddx,
            "evidence_mapping": self.evidence_mapping,
            "evidence_ledgers": self.evidence_ledgers,
            "top_diagnosis": self.top_diagnosis,
            "top_support_score": self.top_support_score,
            "differential_clarity_score": self.differential_clarity_score,
            "risk_exclusion_score": self.risk_exclusion_score,
            "unexplained_evidence_score": self.unexplained_evidence_score,
            "ddx_gap_score": self.ddx_gap_score,
            "TopMissing": self.TopMissing,
            "AltAmbiguity": self.AltAmbiguity,
            "RiskUnexcluded": self.RiskUnexcluded,
            "DDxGap": self.DDxGap,
            "stop_decision": self.stop_decision,
            "stop_reason": self.stop_reason,
            "doctor_action": self.doctor_action,
            "patient_response": self.patient_response,
            "matched_evidence_ids": self.matched_evidence_ids,
            "acquired_evidence_ids": self.acquired_evidence_ids,
            "asked_actions": self.asked_actions,
            "final_diagnosis": self.final_diagnosis,
            "final_answer_correct": self.final_answer_correct,
            "stopped_by": self.stopped_by,
            "critical_unexplained_evidence": self.critical_unexplained_evidence,
        }
