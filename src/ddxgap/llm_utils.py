from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from ddxgap.schemas import DDxItem, DoctorAction, EvidencePoolItem


MAPPING_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["evidence_mapping"],
    "properties": {
        "evidence_mapping": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "diagnosis",
                    "support",
                    "contradiction",
                    "coverage",
                    "missing_key_evidence",
                    "risk_excluded",
                ],
                "properties": {
                    "diagnosis": {"type": "string"},
                    "support": {"type": "integer", "minimum": 0, "maximum": 2},
                    "contradiction": {"type": "integer", "minimum": 0, "maximum": 2},
                    "coverage": {"type": "integer", "minimum": 0, "maximum": 2},
                    "missing_key_evidence": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "risk_excluded": {"type": "boolean"},
                },
            },
        }
    },
}


CLOSURE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "top_diagnosis",
        "top_support_score",
        "differential_clarity_score",
        "risk_exclusion_score",
        "unexplained_evidence_score",
        "ddx_gap_score",
        "stop_decision",
        "stop_reason",
    ],
    "properties": {
        "top_diagnosis": {"type": "string"},
        "top_support_score": {"type": "integer", "minimum": 0, "maximum": 5},
        "differential_clarity_score": {"type": "integer", "minimum": 0, "maximum": 5},
        "risk_exclusion_score": {"type": "integer", "minimum": 0, "maximum": 5},
        "unexplained_evidence_score": {"type": "integer", "minimum": 0, "maximum": 5},
        "ddx_gap_score": {"type": "number"},
        "stop_decision": {"type": "boolean"},
        "stop_reason": {"type": "string"},
    },
}


ACTIVE_DDX_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["active_ddx"],
    "properties": {
        "active_ddx": {
            "type": "array",
            "minItems": 5,
            "maxItems": 5,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["diagnosis", "must_not_miss", "brief_reason"],
                "properties": {
                    "diagnosis": {"type": "string"},
                    "must_not_miss": {"type": "boolean"},
                    "brief_reason": {"type": "string"},
                },
            },
        }
    },
}


DOCTOR_ACTION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action_type", "action", "rationale"],
    "properties": {
        "action_type": {
            "type": "string",
            "enum": ["ask_history", "perform_exam", "order_test", "review_image"],
        },
        "action": {"type": "string"},
        "rationale": {"type": "string"},
    },
}


ACTION_MATCH_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["matched_evidence_ids", "reason"],
    "properties": {
        "matched_evidence_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "reason": {"type": "string"},
    },
}


class LLMResponseError(RuntimeError):
    pass


@dataclass
class OpenAICompatibleClient:
    """Tiny OpenAI-compatible JSON client with mock fallback.

    Set OPENAI_API_KEY for live calls. Optional env vars:
    OPENAI_BASE_URL, OPENAI_MODEL, DDXGAP_MOCK_LLM=1.
    """

    api_key: str | None = None
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4.1-mini"
    max_retries: int = 2
    timeout_seconds: int = 60

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        return cls(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        )

    @property
    def mock_mode(self) -> bool:
        forced_mock = os.getenv("DDXGAP_MOCK_LLM", "").lower() in {"1", "true", "yes"}
        return forced_mock or not self.api_key

    def score_evidence_mapping(
        self,
        payload: dict[str, Any],
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.mock_mode:
            return {"evidence_mapping": []}

        schema = schema or MAPPING_JSON_SCHEMA
        system = (
            "You score evidence against a fixed differential diagnosis. "
            "Return only JSON that matches the provided schema. Scores are 0, 1, or 2."
        )
        user = json.dumps(
            {"schema": schema, "input": payload},
            ensure_ascii=True,
            sort_keys=True,
        )
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                result = self._chat_json(system=system, user=user, schema=schema)
                _validate_mapping_response(result)
                return result
            except (json.JSONDecodeError, LLMResponseError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        raise LLMResponseError(f"LLM JSON scoring failed after retries: {last_error}")

    def update_active_ddx(
        self,
        accumulated_evidence: list[str],
        previous_active_ddx: list[DDxItem] | None = None,
    ) -> list[DDxItem]:
        if self.mock_mode:
            return _mock_update_active_ddx(previous_active_ddx)

        prompt = (
            "You are the doctor agent maintaining an active differential diagnosis list "
            "during a multi-turn diagnostic process.\n\n"
            "You are not generating diagnoses from scratch at every turn unless this is "
            "the first turn. You should update the active DDx based on the accumulated "
            "evidence and the previous active DDx.\n\n"
            "Given:\n"
            "1. Accumulated clinical evidence so far\n"
            "2. Previous active DDx, if available\n\n"
            "Update the active DDx.\n\n"
            "Requirements:\n"
            "- Return exactly 5 diagnoses.\n"
            "- If previous_active_ddx is provided, preserve clinically plausible diagnoses unless new evidence makes them unlikely.\n"
            "- Re-rank diagnoses according to the current accumulated evidence.\n"
            "- Add new diagnoses if the accumulated evidence suggests them.\n"
            "- Remove diagnoses that are now clearly less plausible.\n"
            "- Include must-not-miss high-risk diagnoses when clinically relevant.\n"
            "- Do not overgenerate rare diagnoses unless strongly supported.\n"
            "- For each diagnosis, indicate whether it is must_not_miss.\n"
            "- Provide a brief reason based only on the accumulated evidence.\n"
            "- Do not assume evidence that has not been provided.\n"
            "- Do not use gold_diagnosis.\n\n"
            "Return only valid JSON:\n\n"
            "{\n"
            '  "active_ddx": [\n'
            "    {\n"
            '      "diagnosis": string,\n'
            '      "must_not_miss": boolean,\n'
            '      "brief_reason": string\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Validation:\n"
            "- active_ddx must contain exactly 5 items.\n"
            "- If the model returns fewer or more than 5, raise an error or retry.\n"
            "- Do not silently accept invalid output."
        )
        user = json.dumps(
            {
                "accumulated_evidence": accumulated_evidence,
                "previous_active_ddx": [
                    item.to_dict() for item in previous_active_ddx
                ] if previous_active_ddx else None,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                result = self._chat_json(
                    system=prompt,
                    user=user,
                    schema=ACTIVE_DDX_JSON_SCHEMA,
                    schema_name="ddxgap_active_ddx_update",
                )
                _validate_active_ddx_response(result)
                return [
                    DDxItem.from_dict(item) for item in result["active_ddx"]
                ]
            except (json.JSONDecodeError, LLMResponseError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        raise LLMResponseError(f"LLM active DDx update failed after retries: {last_error}")

    def diagnostic_closure_self_check(
        self,
        accumulated_evidence: list[str],
        ranked_ddx: list[dict[str, Any]],
        evidence_ledgers: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self.mock_mode:
            return _mock_diagnostic_closure_self_check(ranked_ddx, evidence_ledgers)

        prompt = (
            "You are the doctor agent performing an internal diagnostic closure self-check.\n\n"
            "You are deciding whether your current diagnostic process has enough evidence to stop safely.\n\n"
            "Given:\n"
            "1. Accumulated clinical evidence\n"
            "2. Ranked active differential diagnoses\n"
            "3. Evidence ledgers for each diagnosis\n\n"
            "Assess four dimensions:\n\n"
            "1. Top diagnosis support:\n"
            "Does the current top diagnosis have sufficient supporting evidence?\n\n"
            "2. Differential clarity:\n"
            "Has the current top diagnosis been clearly differentiated from the leading alternative diagnoses?\n\n"
            "3. Risk exclusion:\n"
            "Have must-not-miss diagnoses been reasonably excluded?\n\n"
            "4. Unexplained evidence:\n"
            "Is there important evidence that remains unexplained or conflicts with the current top diagnosis?\n\n"
            "Important rules:\n"
            "- Do not stop only because the top diagnosis has the highest raw score.\n"
            "- Do not require every textbook feature to be present.\n"
            "- Do not continue only because minor non-critical evidence is missing.\n"
            "- Prioritize patient safety when must-not-miss diagnoses remain plausible.\n"
            "- Base your judgment on the evidence ledgers and accumulated evidence, not raw_score alone.\n\n"
            "Return only valid JSON:\n\n"
            "{\n"
            '  "top_diagnosis": string,\n'
            '  "top_support_score": integer,\n'
            '  "differential_clarity_score": integer,\n'
            '  "risk_exclusion_score": integer,\n'
            '  "unexplained_evidence_score": integer,\n'
            '  "ddx_gap_score": number,\n'
            '  "stop_decision": boolean,\n'
            '  "stop_reason": string\n'
            "}\n\n"
            "Scores must be integers from 0 to 5.\n\n"
            "ddx_gap_score should be:\n"
            "(5 - top_support_score)\n"
            "+ (5 - differential_clarity_score)\n"
            "+ (5 - risk_exclusion_score)\n"
            "+ unexplained_evidence_score"
        )
        user = json.dumps(
            {
                "accumulated_evidence": accumulated_evidence,
                "ranked_active_ddx": ranked_ddx,
                "evidence_ledgers": evidence_ledgers,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                result = self._chat_json(
                    system=prompt,
                    user=user,
                    schema=CLOSURE_JSON_SCHEMA,
                    schema_name="ddxgap_diagnostic_closure_self_check",
                )
                _validate_closure_response(result)
                return result
            except (json.JSONDecodeError, LLMResponseError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        raise LLMResponseError(
            f"LLM diagnostic closure self-check failed after retries: {last_error}"
        )

    def generate_next_action(
        self,
        accumulated_evidence: list[str],
        active_ddx: list[dict[str, Any]],
        evidence_ledgers: list[dict[str, Any]],
        closure_result: dict[str, Any],
        asked_actions: list[dict[str, Any]],
    ) -> DoctorAction:
        if self.mock_mode:
            return _mock_generate_next_action(asked_actions)

        prompt = (
            "You are the doctor agent continuing a multi-turn diagnostic encounter.\n\n"
            "Given:\n"
            "1. Accumulated clinical evidence\n"
            "2. Current active DDx\n"
            "3. Evidence ledgers\n"
            "4. Diagnostic closure self-check result\n"
            "5. Previously asked actions\n\n"
            "The diagnostic state is not sufficiently closed yet.\n"
            "Choose the single best next diagnostic action.\n\n"
            "Requirements:\n"
            "- Return exactly one action.\n"
            "- The action should target the most important remaining diagnostic gap.\n"
            "- Prefer actions that can distinguish leading DDx, support the top diagnosis, or exclude must-not-miss diagnoses.\n"
            "- Do not repeat previously asked actions.\n"
            "- Do not ask broad unfocused questions unless necessary.\n"
            "- Do not request unavailable external information beyond ordinary history, physical exam, tests, or image review.\n\n"
            "Allowed action_type:\n"
            "- ask_history\n"
            "- perform_exam\n"
            "- order_test\n"
            "- review_image\n\n"
            "Return only valid JSON:\n"
            "{\n"
            '  "action_type": string,\n'
            '  "action": string,\n'
            '  "rationale": string\n'
            "}"
        )
        user = json.dumps(
            {
                "accumulated_evidence": accumulated_evidence,
                "active_ddx": active_ddx,
                "evidence_ledgers": evidence_ledgers,
                "closure_result": closure_result,
                "asked_actions": asked_actions,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                result = self._chat_json(
                    system=prompt,
                    user=user,
                    schema=DOCTOR_ACTION_JSON_SCHEMA,
                    schema_name="ddxgap_next_doctor_action",
                )
                _validate_doctor_action_response(result)
                return DoctorAction.from_dict(result)
            except (json.JSONDecodeError, LLMResponseError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        raise LLMResponseError(f"LLM next action generation failed after retries: {last_error}")

    def match_doctor_action_to_evidence(
        self,
        doctor_action: DoctorAction,
        evidence_pool: list[EvidencePoolItem],
        acquired_evidence_ids: list[str],
    ) -> dict[str, Any]:
        if self.mock_mode:
            return _mock_match_doctor_action_to_evidence(
                doctor_action=doctor_action,
                evidence_pool=evidence_pool,
                acquired_evidence_ids=acquired_evidence_ids,
            )

        prompt = (
            "You are matching a doctor's diagnostic action to a fixed evidence pool.\n\n"
            "You must only select evidence items that are directly requested by the doctor's action.\n"
            "Do not infer new facts.\n"
            "Do not use gold diagnosis.\n"
            "Do not select evidence that has already been acquired.\n"
            "If no evidence item is directly matched, return an empty list.\n\n"
            "Return only valid JSON:\n"
            "{\n"
            '  "matched_evidence_ids": [string],\n'
            '  "reason": string\n'
            "}"
        )
        user = json.dumps(
            {
                "doctor_action": doctor_action.to_dict(),
                "evidence_pool": [item.to_dict() for item in evidence_pool],
                "acquired_evidence_ids": acquired_evidence_ids,
            },
            ensure_ascii=True,
            sort_keys=True,
        )
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                result = self._chat_json(
                    system=prompt,
                    user=user,
                    schema=ACTION_MATCH_JSON_SCHEMA,
                    schema_name="ddxgap_action_evidence_match",
                )
                _validate_action_match_response(result, evidence_pool, acquired_evidence_ids)
                return result
            except (json.JSONDecodeError, LLMResponseError, urllib.error.URLError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))

        raise LLMResponseError(f"LLM action-evidence matching failed after retries: {last_error}")

    def _chat_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        schema_name: str = "ddxgap_evidence_mapping",
    ) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        request = urllib.request.Request(
            url=self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            raw = response.read().decode("utf-8")
        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)


def _validate_mapping_response(data: dict[str, Any]) -> None:
    if not isinstance(data, dict) or "evidence_mapping" not in data:
        raise LLMResponseError("Missing evidence_mapping object.")
    if not isinstance(data["evidence_mapping"], list):
        raise LLMResponseError("evidence_mapping must be a list.")
    for item in data["evidence_mapping"]:
        if not isinstance(item, dict):
            raise LLMResponseError("Each evidence_mapping item must be an object.")
        for key in [
            "diagnosis",
            "support",
            "contradiction",
            "coverage",
            "missing_key_evidence",
            "risk_excluded",
        ]:
            if key not in item:
                raise LLMResponseError(f"Missing evidence_mapping key: {key}")
        for key in ["support", "contradiction", "coverage"]:
            if item[key] not in {0, 1, 2}:
                raise LLMResponseError(f"{key} must be 0, 1, or 2.")
        if not isinstance(item["missing_key_evidence"], list):
            raise LLMResponseError("missing_key_evidence must be a list.")
        if not isinstance(item["risk_excluded"], bool):
            raise LLMResponseError("risk_excluded must be a bool.")


def _validate_closure_response(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise LLMResponseError("Diagnostic closure response must be an object.")
    for key in CLOSURE_JSON_SCHEMA["required"]:
        if key not in data:
            raise LLMResponseError(f"Missing diagnostic closure key: {key}")
    for key in [
        "top_support_score",
        "differential_clarity_score",
        "risk_exclusion_score",
        "unexplained_evidence_score",
    ]:
        if not isinstance(data[key], int) or not 0 <= data[key] <= 5:
            raise LLMResponseError(f"{key} must be an integer from 0 to 5.")
    if not isinstance(data["ddx_gap_score"], (int, float)):
        raise LLMResponseError("ddx_gap_score must be numeric.")
    if not isinstance(data["stop_decision"], bool):
        raise LLMResponseError("stop_decision must be a bool.")


def _validate_active_ddx_response(data: dict[str, Any]) -> None:
    if not isinstance(data, dict) or "active_ddx" not in data:
        raise LLMResponseError("Missing active_ddx object.")
    if not isinstance(data["active_ddx"], list):
        raise LLMResponseError("active_ddx must be a list.")
    if len(data["active_ddx"]) != 5:
        raise LLMResponseError("active_ddx must contain exactly 5 items.")
    for item in data["active_ddx"]:
        if not isinstance(item, dict):
            raise LLMResponseError("Each active_ddx item must be an object.")
        for key in ["diagnosis", "must_not_miss", "brief_reason"]:
            if key not in item:
                raise LLMResponseError(f"Missing active_ddx key: {key}")
        if not isinstance(item["diagnosis"], str) or not item["diagnosis"].strip():
            raise LLMResponseError("diagnosis must be a non-empty string.")
        if not isinstance(item["must_not_miss"], bool):
            raise LLMResponseError("must_not_miss must be a bool.")
        if not isinstance(item["brief_reason"], str):
            raise LLMResponseError("brief_reason must be a string.")


def _validate_doctor_action_response(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise LLMResponseError("Doctor action response must be an object.")
    for key in ["action_type", "action", "rationale"]:
        if key not in data or not isinstance(data[key], str) or not data[key].strip():
            raise LLMResponseError(f"{key} must be a non-empty string.")
    if data["action_type"] not in {
        "ask_history",
        "perform_exam",
        "order_test",
        "review_image",
    }:
        raise LLMResponseError("Invalid action_type.")


def _validate_action_match_response(
    data: dict[str, Any],
    evidence_pool: list[EvidencePoolItem],
    acquired_evidence_ids: list[str],
) -> None:
    if not isinstance(data, dict) or "matched_evidence_ids" not in data:
        raise LLMResponseError("Missing matched_evidence_ids.")
    if not isinstance(data["matched_evidence_ids"], list):
        raise LLMResponseError("matched_evidence_ids must be a list.")
    available_ids = {item.evidence_id for item in evidence_pool}
    acquired = set(acquired_evidence_ids)
    for evidence_id in data["matched_evidence_ids"]:
        if evidence_id not in available_ids:
            raise LLMResponseError(f"Unknown matched evidence_id: {evidence_id}")
        if evidence_id in acquired:
            raise LLMResponseError(f"Evidence already acquired: {evidence_id}")
    if "reason" not in data or not isinstance(data["reason"], str):
        raise LLMResponseError("reason must be a string.")


def _mock_update_active_ddx(
    previous_active_ddx: list[DDxItem] | None = None,
) -> list[DDxItem]:
    if previous_active_ddx:
        retained = list(previous_active_ddx[:5])
    else:
        retained = []

    fillers = [
        DDxItem("Most likely working diagnosis", False, "Placeholder in mock mode based on accumulated evidence."),
        DDxItem("Common alternative diagnosis", False, "Placeholder in mock mode for a plausible common alternative."),
        DDxItem("Must-not-miss acute diagnosis", True, "Placeholder in mock mode for safety-sensitive consideration."),
        DDxItem("Medication or exposure-related diagnosis", False, "Placeholder in mock mode for exposure-linked causes."),
        DDxItem("Systemic inflammatory or infectious diagnosis", True, "Placeholder in mock mode for high-risk systemic disease."),
    ]
    diagnoses = {item.diagnosis for item in retained}
    for item in fillers:
        if len(retained) == 5:
            break
        if item.diagnosis not in diagnoses:
            retained.append(item)
            diagnoses.add(item.diagnosis)
    return retained[:5]


def _mock_generate_next_action(asked_actions: list[dict[str, Any]]) -> DoctorAction:
    candidates = [
        DoctorAction("ask_history", "Ask about associated symptoms", "Clarify symptoms that may separate leading diagnoses."),
        DoctorAction("ask_history", "Ask about medication and exposure history", "Look for medication or exposure-related causes."),
        DoctorAction("perform_exam", "Perform targeted physical examination", "Seek examination findings relevant to the differential."),
        DoctorAction("order_test", "Order relevant laboratory testing", "Use objective tests to reduce diagnostic uncertainty."),
        DoctorAction("review_image", "Review available diagnostic imaging", "Assess whether imaging evidence can distinguish the DDx."),
    ]
    asked = {str(item.get("action", "")).lower() for item in asked_actions}
    for candidate in candidates:
        if candidate.action.lower() not in asked:
            return candidate
    return DoctorAction("ask_history", "Ask for any remaining relevant history", "Continue gathering unrevealed case evidence.")


def _mock_match_doctor_action_to_evidence(
    doctor_action: DoctorAction,
    evidence_pool: list[EvidencePoolItem],
    acquired_evidence_ids: list[str],
) -> dict[str, Any]:
    acquired = set(acquired_evidence_ids)
    action_text = f"{doctor_action.action_type} {doctor_action.action}".lower()
    category_terms = {
        "ask_history": ["history", "symptom", "medication", "exposure", "social"],
        "perform_exam": ["exam", "physical", "vital"],
        "order_test": ["test", "laboratory", "lab", "urinalysis", "blood"],
        "review_image": ["image", "imaging", "x-ray", "ct", "ultrasound"],
    }

    matched: list[str] = []
    for item in evidence_pool:
        if item.evidence_id in acquired:
            continue
        trigger_text = " ".join(item.trigger_intents).replace("_", " ").lower()
        category_text = item.category.replace("_", " ").lower()
        if any(term in action_text for term in trigger_text.split()):
            matched.append(item.evidence_id)
        elif any(term in action_text or term in category_text for term in category_terms.get(doctor_action.action_type, [])):
            matched.append(item.evidence_id)
        if matched:
            break

    return {
        "matched_evidence_ids": matched,
        "reason": "Mock trigger/category matching.",
    }


def _mock_diagnostic_closure_self_check(
    ranked_ddx: list[dict[str, Any]],
    evidence_ledgers: list[dict[str, Any]],
) -> dict[str, Any]:
    if not ranked_ddx:
        return {
            "top_diagnosis": "",
            "top_support_score": 0,
            "differential_clarity_score": 0,
            "risk_exclusion_score": 0,
            "unexplained_evidence_score": 5,
            "ddx_gap_score": 20.0,
            "stop_decision": False,
            "stop_reason": "Continue: no ranked differential diagnosis is available.",
        }

    top_diagnosis = str(ranked_ddx[0]["diagnosis"])
    ledger_by_diagnosis = {
        str(item["diagnosis"]): item for item in evidence_ledgers
    }
    top_ledger = ledger_by_diagnosis.get(top_diagnosis, {})
    top_raw = float(top_ledger.get("raw_score", ranked_ddx[0].get("score", 0)))
    alt_raw = [
        float(item.get("raw_score", 0))
        for item in evidence_ledgers
        if str(item.get("diagnosis")) != top_diagnosis
    ]
    top_support_score = _clamp_score(
        5 if not top_ledger.get("missing_key_evidence") else max(1, round(top_raw * 1.5))
    )
    differential_clarity_score = _clamp_score(
        5 if not alt_raw else 5 - max(0, 2 - int(top_raw - max(alt_raw)))
    )
    unresolved_risks = [
        risk
        for item in evidence_ledgers
        for risk in item.get("unresolved_risk", [])
    ]
    risk_exclusion_score = 5 if not unresolved_risks else 1
    unexplained_evidence_score = _clamp_score(
        len(top_ledger.get("unexplained_or_conflicting_evidence", []))
    )
    ddx_gap_score = float(
        (5 - top_support_score)
        + (5 - differential_clarity_score)
        + (5 - risk_exclusion_score)
        + unexplained_evidence_score
    )
    stop_decision = ddx_gap_score <= 1 and not unresolved_risks
    if stop_decision:
        stop_reason = (
            f"Stop: {top_diagnosis} has sufficient ledger support, leading alternatives "
            "are less supported, and must-not-miss risks are reasonably excluded."
        )
    else:
        stop_reason = (
            f"Continue: diagnostic closure self-check finds remaining DDx gap "
            f"{ddx_gap_score:.1f} for {top_diagnosis}."
        )
    return {
        "top_diagnosis": top_diagnosis,
        "top_support_score": top_support_score,
        "differential_clarity_score": differential_clarity_score,
        "risk_exclusion_score": risk_exclusion_score,
        "unexplained_evidence_score": unexplained_evidence_score,
        "ddx_gap_score": ddx_gap_score,
        "stop_decision": stop_decision,
        "stop_reason": stop_reason,
    }


def _clamp_score(value: int | float) -> int:
    return max(0, min(5, int(value)))
