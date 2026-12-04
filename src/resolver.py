import json
import re
from pathlib import Path
from typing import Any, Dict, List
import ollama
from pydantic import BaseModel, Field


DEFAULT_LEXICON_PATH = Path(__file__).resolve().parent.parent / "data" / "indian_dosing_lexicon.json"


class ResolvedAbbreviation(BaseModel):
    abbreviation: str = Field(..., description="Short term found in the discharge summary")
    resolved_meaning: str = Field(..., description="Resolved meaning in context")
    hindi_meaning: str = Field(default="", description="Hindi translation in Devanagari")
    is_ambiguous: bool = Field(default=False, description="True only if multiple meanings fit in context")
    evidence_span: str = Field(default="", description="Short snippet showing how the term appeared")


class ResolutionResult(BaseModel):
    normalized_text: str = Field(..., description="Discharge text with abbreviations expanded clearly")
    resolved_items: List[ResolvedAbbreviation] = Field(default_factory=list)
    unrecognized_shorthand: List[str] = Field(default_factory=list)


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


def load_lexicon(lexicon_path: Path = DEFAULT_LEXICON_PATH) -> Dict[str, Any]:
    if not lexicon_path.exists():
        return {"dosing_shorthand": {}, "ambiguous_clinical_terms": {}}
    with lexicon_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_lexicon_candidates(text: str, lexicon: Dict[str, Any]) -> Dict[str, Any]:
    matches: Dict[str, Any] = {}
    all_terms: Dict[str, Any] = {}
    all_terms.update(lexicon.get("dosing_shorthand", {}))
    all_terms.update(lexicon.get("ambiguous_clinical_terms", {}))

    for abbr in all_terms:
        pattern = rf"\b{re.escape(abbr)}\b"
        if re.search(pattern, text, flags=re.IGNORECASE):
            matches[abbr] = all_terms[abbr]
    return matches


def _deterministic_normalize(text: str, candidates: Dict[str, Any]) -> str:
    out = text
    for abbr, info in candidates.items():
        meaning = info.get("default", "") if isinstance(info, dict) else (info[0] if info else "")
        if meaning:
            out = re.sub(rf"\b{re.escape(abbr)}\b", meaning, out, flags=re.IGNORECASE)
    return out


def resolve_abbreviations(
    discharge_text: str,
    model: str = "llama3.2:3b",
    lexicon_path: Path = DEFAULT_LEXICON_PATH,
    temperature: float = 0.0,
    num_predict: int = 350,
    num_ctx: int = 1024,
) -> ResolutionResult:
    lexicon = load_lexicon(lexicon_path)
    candidates = find_lexicon_candidates(discharge_text, lexicon)

    compact_ref = {}
    for abbr, val in candidates.items():
        if isinstance(val, dict):
            compact_ref[abbr] = {
                "default": val.get("default", ""),
                "alts": val.get("contextual_alternatives", []),
                "hi": val.get("hindi", ""),
            }
        else:
            compact_ref[abbr] = val

    system_prompt = (
        "You resolve clinical abbreviations in Indian discharge notes using the reference map and context. "
        "Never invent facts or doses. Set is_ambiguous=false when the context clearly matches one meaning "
        "(such as TDS=three times daily, PC=after meals, HS=at bedtime, SOS=if needed, Tab=tablet). "
        "Set is_ambiguous=true only when multiple meanings genuinely fit (e.g., OD for eye drops vs tablets). "
        "Always fill normalized_text with the expanded note. Return valid JSON only."
    )

    user_prompt = (
        f"Note: {discharge_text}\n"
        f"Ref: {json.dumps(compact_ref, ensure_ascii=False)}\n"
        'JSON schema: {"normalized_text": "expanded full note", "resolved_items": '
        '[{"abbreviation": "str", "resolved_meaning": "str", "hindi_meaning": "Devanagari str", '
        '"is_ambiguous": false, "evidence_span": "str"}], "unrecognized_shorthand": ["str"]}'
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
        res = ResolutionResult.model_validate(parsed)
        if res.normalized_text.strip() == discharge_text.strip():
            res.normalized_text = _deterministic_normalize(discharge_text, candidates)
        return res
    except Exception:
        fallback_items: List[ResolvedAbbreviation] = []
        for abbr, info in candidates.items():
            if isinstance(info, dict):
                meaning = info.get("default", "")
                hindi = info.get("hindi", "")
                alts = info.get("contextual_alternatives", [])
            else:
                meaning = info[0] if info else ""
                hindi = ""
                alts = info
            fallback_items.append(
                ResolvedAbbreviation(
                    abbreviation=abbr,
                    resolved_meaning=meaning,
                    hindi_meaning=hindi,
                    is_ambiguous=len(alts) > 1,
                    evidence_span=abbr,
                )
            )
        return ResolutionResult(
            normalized_text=_deterministic_normalize(discharge_text, candidates),
            resolved_items=fallback_items,
            unrecognized_shorthand=[],
        )