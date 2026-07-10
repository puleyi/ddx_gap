from __future__ import annotations

from ddxgap.llm_utils import OpenAICompatibleClient
from ddxgap.schemas import DoctorAction, EvidencePoolItem, PatientSimulatorResult


UNAVAILABLE_BY_ACTION_TYPE = {
    "ask_history": "The case record does not mention this information.",
    "perform_exam": "No relevant examination finding is available in the case record.",
    "order_test": "This test result is not available in the case record.",
    "review_image": "No relevant image or diagnostic visual result is available in the case record.",
}


class EvidenceGroundedPatientSimulator:
    """Strict patient simulator backed only by fixed case evidence_pool items."""

    def __init__(self, llm_client: OpenAICompatibleClient | None = None) -> None:
        self.llm_client = llm_client or OpenAICompatibleClient()

    def respond(
        self,
        doctor_action: DoctorAction,
        evidence_pool: list[EvidencePoolItem],
        acquired_evidence_ids: list[str],
    ) -> PatientSimulatorResult:
        match = self.llm_client.match_doctor_action_to_evidence(
            doctor_action=doctor_action,
            evidence_pool=evidence_pool,
            acquired_evidence_ids=acquired_evidence_ids,
        )
        matched_ids = list(dict.fromkeys(match["matched_evidence_ids"]))
        if matched_ids:
            by_id = {item.evidence_id: item for item in evidence_pool}
            responses = [
                by_id[evidence_id].patient_response
                for evidence_id in matched_ids
                if evidence_id in by_id
            ]
            return PatientSimulatorResult(
                matched=True,
                matched_evidence_ids=matched_ids,
                patient_response=" ".join(responses),
            )

        if self._action_targets_acquired_evidence(
            doctor_action=doctor_action,
            evidence_pool=evidence_pool,
            acquired_evidence_ids=acquired_evidence_ids,
        ):
            return PatientSimulatorResult(
                matched=False,
                matched_evidence_ids=[],
                patient_response="This information has already been provided.",
                unavailable_reason="already_provided",
            )

        unavailable = UNAVAILABLE_BY_ACTION_TYPE.get(
            doctor_action.action_type,
            "This information is not available in the case record.",
        )
        return PatientSimulatorResult(
            matched=False,
            matched_evidence_ids=[],
            patient_response=unavailable,
            unavailable_reason="not_available",
        )

    @staticmethod
    def _action_targets_acquired_evidence(
        doctor_action: DoctorAction,
        evidence_pool: list[EvidencePoolItem],
        acquired_evidence_ids: list[str],
    ) -> bool:
        acquired = set(acquired_evidence_ids)
        action_text = f"{doctor_action.action_type} {doctor_action.action}".lower()
        for item in evidence_pool:
            if item.evidence_id not in acquired:
                continue
            trigger_text = " ".join(item.trigger_intents).replace("_", " ").lower()
            if any(term and term in action_text for term in trigger_text.split()):
                return True
        return False
