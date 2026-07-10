from __future__ import annotations

from typing import Any

from ddxgap.llm_utils import LLMResponseError, MAPPING_JSON_SCHEMA, OpenAICompatibleClient
from ddxgap.schemas import (
    CaseSpec,
    DDxItem,
    DiagnosticClosureResult,
    EvidenceLedger,
    EvidenceMapping,
    TurnResult,
)


class DDxGapController:
    """DDxGap diagnostic closure controller.

    Active DDx is maintained as fixed-size doctor-agent state. Evidence shards
    accumulate, the DDx is updated and rescored each turn, and stopping is
    decided by an internal diagnostic closure self-check over evidence ledgers.
    """

    def __init__(
        self,
        gap_threshold: int = 0,
        llm_client: OpenAICompatibleClient | None = None,
        use_llm_mapping: bool = False,
    ) -> None:
        self.gap_threshold = gap_threshold
        self.llm_client = llm_client
        self.use_llm_mapping = use_llm_mapping
        self._active_ddx_by_case: dict[str, list[DDxItem]] = {}

    def evaluate_turn(
        self,
        case: CaseSpec,
        turn_id: int,
        accumulated_evidence: list[str],
        asked_actions: list[dict[str, Any]] | None = None,
        acquired_evidence_ids: list[str] | None = None,
        generate_action: bool = True,
    ) -> TurnResult:
        asked_actions = asked_actions or []
        acquired_evidence_ids = acquired_evidence_ids or []
        updated_active_ddx = self._update_active_ddx(
            case=case,
            accumulated_evidence=accumulated_evidence,
        )
        mapping = self._build_mapping(
            case=case,
            accumulated_evidence=accumulated_evidence,
            active_ddx=updated_active_ddx,
        )
        ranked = sorted(mapping, key=lambda item: item.score, reverse=True)
        top = ranked[0]
        evidence_ledgers = self.build_evidence_ledgers(
            case=case,
            accumulated_evidence=accumulated_evidence,
            mapping=mapping,
            ranked=ranked,
        )
        ranked_ddx = [
            {
                "diagnosis": item.diagnosis,
                "score": item.score,
                "must_not_miss": item.must_not_miss,
                "brief_reason": self._brief_reason(item.diagnosis, updated_active_ddx),
            }
            for item in ranked
        ]

        top_missing = 1 if top.missing_key_evidence else 0
        alt_ambiguity = self._alt_ambiguity(case, ranked)
        risk_unexcluded = 1 if self._has_unexcluded_risk(mapping, case) else 0
        critical_unexplained = self._critical_unexplained(case, accumulated_evidence)
        ddx_gap = top_missing + alt_ambiguity + risk_unexcluded

        closure = self._diagnostic_closure_self_check(
            accumulated_evidence=accumulated_evidence,
            ranked_ddx=ranked_ddx,
            evidence_ledgers=[item.to_dict() for item in evidence_ledgers],
        )
        doctor_action = None
        if generate_action and not closure.stop_decision:
            doctor_action = self._generate_next_action(
                accumulated_evidence=accumulated_evidence,
                active_ddx=ranked_ddx,
                evidence_ledgers=[item.to_dict() for item in evidence_ledgers],
                closure=closure,
                asked_actions=asked_actions,
            )

        return TurnResult(
            case_id=case.case_id,
            turn_id=turn_id,
            accumulated_evidence=list(accumulated_evidence),
            active_ddx=ranked_ddx,
            evidence_mapping=[item.to_dict() for item in mapping],
            evidence_ledgers=[item.to_dict() for item in evidence_ledgers],
            top_diagnosis=closure.top_diagnosis,
            top_support_score=closure.top_support_score,
            differential_clarity_score=closure.differential_clarity_score,
            risk_exclusion_score=closure.risk_exclusion_score,
            unexplained_evidence_score=closure.unexplained_evidence_score,
            ddx_gap_score=closure.ddx_gap_score,
            TopMissing=top_missing,
            AltAmbiguity=alt_ambiguity,
            RiskUnexcluded=risk_unexcluded,
            DDxGap=ddx_gap,
            stop_decision=closure.stop_decision,
            stop_reason=closure.stop_reason,
            doctor_action=doctor_action.to_dict() if doctor_action else None,
            acquired_evidence_ids=list(acquired_evidence_ids),
            asked_actions=list(asked_actions),
            critical_unexplained_evidence=critical_unexplained,
        )

    def _update_active_ddx(
        self,
        case: CaseSpec,
        accumulated_evidence: list[str],
    ) -> list[DDxItem]:
        previous_active_ddx = self._active_ddx_by_case.get(case.case_id)
        if previous_active_ddx is None and case.active_ddx:
            previous_active_ddx = case.active_ddx

        client = self.llm_client or OpenAICompatibleClient()
        updated = client.update_active_ddx(
            accumulated_evidence=accumulated_evidence,
            previous_active_ddx=previous_active_ddx,
        )
        if len(updated) != 5:
            raise LLMResponseError("Updated active_ddx must contain exactly 5 items.")

        self._active_ddx_by_case[case.case_id] = updated
        return updated

    def _generate_next_action(
        self,
        accumulated_evidence: list[str],
        active_ddx: list[dict[str, Any]],
        evidence_ledgers: list[dict[str, Any]],
        closure: DiagnosticClosureResult,
        asked_actions: list[dict[str, Any]],
    ):
        client = self.llm_client or OpenAICompatibleClient()
        return client.generate_next_action(
            accumulated_evidence=accumulated_evidence,
            active_ddx=active_ddx,
            evidence_ledgers=evidence_ledgers,
            closure_result=closure.to_dict(),
            asked_actions=asked_actions,
        )

    def build_evidence_ledgers(
        self,
        case: CaseSpec,
        accumulated_evidence: list[str],
        mapping: list[EvidenceMapping],
        ranked: list[EvidenceMapping],
    ) -> list[EvidenceLedger]:
        evidence_text = " ".join(accumulated_evidence).lower()
        top_diagnosis = ranked[0].diagnosis if ranked else ""
        ledgers: list[EvidenceLedger] = []

        for item in mapping:
            support_keys = case.key_support_evidence.get(item.diagnosis, [])
            exclusion_keys = case.key_exclusion_evidence.get(item.diagnosis, [])
            matched_support = [
                evidence
                for evidence in support_keys
                if self._positive_evidence_present(evidence, evidence_text)
            ]
            missing_support = [
                evidence
                for evidence in support_keys
                if not self._positive_evidence_present(evidence, evidence_text)
            ]
            matched_contradiction = [
                evidence
                for evidence in exclusion_keys
                if self._evidence_present(evidence, evidence_text)
            ]
            unresolved_risk = []
            if item.must_not_miss and not item.risk_excluded:
                unresolved_risk = [
                    evidence
                    for evidence in exclusion_keys
                    if not self._evidence_present(evidence, evidence_text)
                ] or [item.diagnosis]
            unexplained = (
                self._critical_unexplained(case, accumulated_evidence)
                if item.diagnosis == top_diagnosis
                else []
            )

            ledgers.append(
                EvidenceLedger(
                    diagnosis=item.diagnosis,
                    must_not_miss=item.must_not_miss,
                    matched_supporting_evidence=matched_support,
                    missing_key_evidence=missing_support,
                    matched_contradictory_evidence=matched_contradiction,
                    unresolved_risk=unresolved_risk,
                    unexplained_or_conflicting_evidence=unexplained,
                    raw_score=float(item.score),
                )
            )

        return sorted(ledgers, key=lambda ledger: ledger.raw_score, reverse=True)

    def _diagnostic_closure_self_check(
        self,
        accumulated_evidence: list[str],
        ranked_ddx: list[dict[str, Any]],
        evidence_ledgers: list[dict[str, Any]],
    ) -> DiagnosticClosureResult:
        client = self.llm_client or OpenAICompatibleClient()
        try:
            result = client.diagnostic_closure_self_check(
                accumulated_evidence=accumulated_evidence,
                ranked_ddx=ranked_ddx,
                evidence_ledgers=evidence_ledgers,
            )
        except LLMResponseError:
            result = OpenAICompatibleClient().diagnostic_closure_self_check(
                accumulated_evidence=accumulated_evidence,
                ranked_ddx=ranked_ddx,
                evidence_ledgers=evidence_ledgers,
            )
        return DiagnosticClosureResult.from_dict(result)

    def _build_mapping(
        self,
        case: CaseSpec,
        accumulated_evidence: list[str],
        active_ddx: list[DDxItem],
    ) -> list[EvidenceMapping]:
        if self.use_llm_mapping and self.llm_client and not self.llm_client.mock_mode:
            try:
                llm_mapping = self._build_llm_mapping(
                    case=case,
                    accumulated_evidence=accumulated_evidence,
                    active_ddx=active_ddx,
                )
                if llm_mapping:
                    return llm_mapping
            except LLMResponseError:
                pass

        return self._build_rule_mapping(
            case=case,
            accumulated_evidence=accumulated_evidence,
            active_ddx=active_ddx,
        )

    def _build_rule_mapping(
        self,
        case: CaseSpec,
        accumulated_evidence: list[str],
        active_ddx: list[DDxItem],
    ) -> list[EvidenceMapping]:
        evidence_text = " ".join(accumulated_evidence).lower()
        mapped: list[EvidenceMapping] = []

        for ddx in active_ddx:
            support_keys = case.key_support_evidence.get(ddx.diagnosis, [])
            exclusion_keys = case.key_exclusion_evidence.get(ddx.diagnosis, [])

            matched_support = [
                item
                for item in support_keys
                if self._positive_evidence_present(item, evidence_text)
            ]
            missing_support = [
                item
                for item in support_keys
                if not self._positive_evidence_present(item, evidence_text)
            ]
            matched_exclusion = [
                item for item in exclusion_keys if self._evidence_present(item, evidence_text)
            ]

            support = self._bucket_score(len(matched_support), len(support_keys))
            coverage = support
            contradiction = self._bucket_score(len(matched_exclusion), len(exclusion_keys))
            risk_excluded = bool(matched_exclusion) if ddx.must_not_miss else False
            score = support + coverage - contradiction

            mapped.append(
                EvidenceMapping(
                    diagnosis=ddx.diagnosis,
                    support=support,
                    contradiction=contradiction,
                    coverage=coverage,
                    missing_key_evidence=missing_support,
                    risk_excluded=risk_excluded,
                    score=score,
                    must_not_miss=ddx.must_not_miss,
                )
            )

        return mapped

    def _build_llm_mapping(
        self,
        case: CaseSpec,
        accumulated_evidence: list[str],
        active_ddx: list[DDxItem],
    ) -> list[EvidenceMapping]:
        if not self.llm_client:
            return []

        payload: dict[str, Any] = {
            "case_id": case.case_id,
            "initial_info": case.initial_info,
            "accumulated_evidence": accumulated_evidence,
            "active_ddx": [
                {
                    "diagnosis": item.diagnosis,
                    "must_not_miss": item.must_not_miss,
                }
                for item in active_ddx
            ],
            "key_support_evidence": case.key_support_evidence,
            "key_exclusion_evidence": case.key_exclusion_evidence,
        }
        response = self.llm_client.score_evidence_mapping(
            payload=payload,
            schema=MAPPING_JSON_SCHEMA,
        )
        by_diagnosis = {
            str(item["diagnosis"]): item for item in response.get("evidence_mapping", [])
        }
        mapped: list[EvidenceMapping] = []
        for ddx in active_ddx:
            raw = by_diagnosis.get(ddx.diagnosis)
            if not raw:
                return []
            support = int(raw["support"])
            contradiction = int(raw["contradiction"])
            coverage = int(raw["coverage"])
            score = support + coverage - contradiction
            mapped.append(
                EvidenceMapping(
                    diagnosis=ddx.diagnosis,
                    support=support,
                    contradiction=contradiction,
                    coverage=coverage,
                    missing_key_evidence=[
                        str(item) for item in raw["missing_key_evidence"]
                    ],
                    risk_excluded=bool(raw["risk_excluded"]),
                    score=score,
                    must_not_miss=ddx.must_not_miss,
                )
            )
        return mapped

    def _alt_ambiguity(self, case: CaseSpec, ranked: list[EvidenceMapping]) -> int:
        top = ranked[0]
        rank2_rank3 = ranked[1:3]
        close_score = any((top.score - alt.score) <= 1 for alt in rank2_rank3)
        missing_diff = any(
            item in top.missing_key_evidence
            for item in case.key_differentiating_evidence
        )
        return 1 if close_score or missing_diff else 0

    def _has_unexcluded_risk(
        self,
        mapping: list[EvidenceMapping],
        case: CaseSpec,
    ) -> bool:
        for item in mapping:
            if item.must_not_miss and not item.risk_excluded:
                return True
        return False

    def _critical_unexplained(
        self,
        case: CaseSpec,
        accumulated_evidence: list[str],
    ) -> list[str]:
        evidence_text = " ".join(accumulated_evidence).lower()
        return [
            item
            for item in case.critical_unexplained_evidence
            if self._evidence_present(item, evidence_text)
        ]

    @staticmethod
    def _bucket_score(matched: int, total: int) -> int:
        if total == 0 or matched == 0:
            return 0
        if matched == total:
            return 2
        return 1

    @staticmethod
    def _evidence_present(needle: str, haystack: str) -> bool:
        return needle.lower() in haystack

    @classmethod
    def _positive_evidence_present(cls, needle: str, haystack: str) -> bool:
        needle = needle.lower()
        if needle not in haystack:
            return False
        negated_forms = [
            f"no {needle}",
            f"without {needle}",
            f"denies {needle}",
            f"{needle} is absent",
            f"{needle} are absent",
        ]
        return not any(form in haystack for form in negated_forms)

    @staticmethod
    def _brief_reason(diagnosis: str, active_ddx: list[DDxItem]) -> str | None:
        for item in active_ddx:
            if item.diagnosis == diagnosis:
                return item.brief_reason
        return None
