import json
import re
from typing import Any, Dict, List, Optional
import ollama
from pydantic import BaseModel, Field

from src.resolver import ResolutionResult, resolve_abbreviations


class PatientInstructions(BaseModel):
    simple_english: str = Field(..., description="Clear, plain-language instructions in English")
    hindi: str = Field(..., description="Clear, plain-language instructions in Hindi using Devanagari")
    key_medications_summary: List[str] = Field(
        default_factory=list,
        description="Short list of medication timings preserved from the note",
    )


def _extract_json_obj(raw: str) -> Dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def rewrite_patient_instructions(
    discharge_text: str,
    resolution: Optional[ResolutionResult] = None,
    model: str = "llama3.2:3b",
    temperature: float = 0.1,
    num_predict: int = 450,
    num_ctx: int = 1024,
) -> PatientInstructions:
    if resolution is None:
        resolution = resolve_abbreviations(discharge_text, model=model, num_ctx=num_ctx)

    resolved_brief = [
        {
            "abbr": item.abbreviation,
            "meaning": item.resolved_meaning,
            "hi": item.hindi_meaning,
        }
        for item in resolution.resolved_items
    ]

    system_prompt = (
        "Convert clinical discharge notes into clear, patient-friendly instructions in Simple English and Hindi. "
        "Rules:\n"
        "1. Keep every medicine name, dose number, frequency (once/twice/three times daily, bedtime, if needed), "
        "meal timing (before/after food), duration, and temperature/symptom condition from the note.\n"
        "2. Do NOT add new medical facts or diagnoses.\n"
        "3. Write 'simple_english' in plain English (no raw abbreviations like TDS, PC, HS, SOS).\n"
        "4. Write 'hindi' in Hindi using Devanagari script (e.g., दिन में तीन बार, रात को सोते समय, खाने के बाद).\n"
        "5. Return valid JSON only."
    )

    user_prompt = (
        f"Note: {discharge_text}\n"
        f"Resolved: {json.dumps(resolved_brief, ensure_ascii=False)}\n"
        'JSON schema: {"simple_english": "plain English instructions", '
        '"hindi": "Devanagari Hindi instructions", "key_medications_summary": ["str"]}'
    )

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format="json",
        options={
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    )

    raw_content = response["message"]["content"]
    try:
        parsed = _extract_json_obj(raw_content)
        inst = PatientInstructions.model_validate(parsed)
        if not inst.simple_english.strip():
            inst.simple_english = resolution.normalized_text
        if not inst.hindi.strip():
            inst.hindi = resolution.normalized_text
        return inst
    except Exception:
        hi_parts = [f"{item.resolved_meaning} ({item.hindi_meaning})" for item in resolution.resolved_items if item.hindi_meaning]
        return PatientInstructions(
            simple_english=resolution.normalized_text,
            hindi=" | ".join(hi_parts) if hi_parts else resolution.normalized_text,
            key_medications_summary=[
                f"{item.abbreviation}: {item.resolved_meaning}" for item in resolution.resolved_items
            ],
        )