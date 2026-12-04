import re
from typing import Dict, List
from pydantic import BaseModel, Field
import textstat

from src.resolver import ResolutionResult
from src.rewriter import PatientInstructions


class VerificationReport(BaseModel):
    flesch_kincaid_grade: float = Field(..., description="Grade level of simple English output")
    flesch_reading_ease: float = Field(..., description="Reading ease score (higher = easier)")
    missing_numbers_or_doses: List[str] = Field(
        default_factory=list,
        description="Numbers/dosages in source note not found in simple English output",
    )
    missing_frequencies: List[str] = Field(
        default_factory=list,
        description="Dosing frequencies/timings not reflected in rewrites",
    )
    hindi_script_present: bool = Field(
        default=False,
        description="Whether Devanagari characters are present in the Hindi output",
    )
    factual_grounding_score: float = Field(
        default=1.0,
        description="Heuristic score (0.0 to 1.0) reflecting retention of source elements",
    )
    warnings: List[str] = Field(default_factory=list)


FREQUENCY_CUES = {
    "OD": ["once daily", "once a day", "1 time", "दिन में एक बार"],
    "BD": ["twice daily", "twice a day", "two times", "2 times", "दिन में दो बार"],
    "BID": ["twice daily", "twice a day", "2 times", "दिन में दो बार"],
    "TDS": ["three times", "thrice", "3 times", "दिन में तीन बार"],
    "TID": ["three times", "thrice", "3 times", "दिन में तीन बार"],
    "QID": ["four times", "4 times", "दिन में चार बार"],
    "HS": ["bedtime", "before sleep", "at night", "रात को सोते समय"],
    "SOS": ["if needed", "when needed", "symptoms", "ज़रूरत पड़ने पर"],
    "PRN": ["as needed", "when needed", "आवश्यकता अनुसार"],
    "STAT": ["immediately", "right away", "तुरंत"],
    "AC": ["before meal", "before food", "before eating", "खाने से पहले"],
    "PC": ["after meal", "after food", "after eating", "खाने के बाद"],
}


def _safe_readability(text: str) -> Dict[str, float]:
    cleaned = text.strip()
    if not cleaned:
        return {"grade": 0.0, "ease": 0.0}
    try:
        grade = float(textstat.flesch_kincaid_grade(cleaned))
        ease = float(textstat.flesch_reading_ease(cleaned))
        return {"grade": round(grade, 2), "ease": round(ease, 2)}
    except Exception:
        words = re.findall(r"\b\w+\b", cleaned)
        sentences = max(1, len(re.findall(r"[.!?]+", cleaned)))
        avg_words = len(words) / sentences
        approx_grade = max(1.0, min(16.0, 0.39 * avg_words + 4.0))
        return {"grade": round(approx_grade, 2), "ease": 50.0}


def _extract_source_numbers(text: str) -> List[str]:
    # Captures doses, counts, and durations like 500, 10, 3, 14, 2.5
    return re.findall(r"\b\d+(?:\.\d+)?\b", text)


def verify_instructions(
    discharge_text: str,
    resolution: ResolutionResult,
    instructions: PatientInstructions,
) -> VerificationReport:
    readability = _safe_readability(instructions.simple_english)
    warnings: List[str] = []

    source_nums = _extract_source_numbers(discharge_text)
    eng_lower = instructions.simple_english.lower()
    hindi_text = instructions.hindi
    combined_rewrites = f"{eng_lower} {hindi_text.lower()}"

    missing_nums: List[str] = []
    for num in source_nums:
        # Ignore standalone 'x' multiplier context if written as x3 vs 3
        pattern = rf"(?<!\w){re.escape(num)}(?!\w)"
        if not re.search(pattern, instructions.simple_english) and not re.search(pattern, hindi_text):
            missing_nums.append(num)

    if missing_nums:
        warnings.append(f"Numbers/doses not found in output: {', '.join(sorted(set(missing_nums)))}")

    missing_freqs: List[str] = []
    for item in resolution.resolved_items:
        abbr_upper = item.abbreviation.upper()
        cues = FREQUENCY_CUES.get(abbr_upper, [])
        if cues:
            if not any(cue.lower() in combined_rewrites for cue in cues):
                missing_freqs.append(abbr_upper)

    if missing_freqs:
        warnings.append(f"Frequency/timing cues may be missing for: {', '.join(sorted(set(missing_freqs)))}")

    has_devanagari = bool(re.search(r"[\u0900-\u097F]", hindi_text))
    if not has_devanagari:
        warnings.append("Hindi output does not contain Devanagari script.")

    if readability["grade"] > 9.0:
        warnings.append(f"Simple English grade level ({readability['grade']}) may be too complex for patients.")

    # Compute heuristic grounding score
    total_checks = max(1, len(set(source_nums)) + len(missing_freqs) + 1)
    num_penalties = len(set(missing_nums))
    freq_penalties = len(set(missing_freqs))
    script_penalty = 0 if has_devanagari else 1

    raw_score = 1.0 - (0.20 * num_penalties + 0.20 * freq_penalties + 0.15 * script_penalty)
    grounding_score = round(max(0.0, min(1.0, raw_score)), 3)

    return VerificationReport(
        flesch_kincaid_grade=readability["grade"],
        flesch_reading_ease=readability["ease"],
        missing_numbers_or_doses=sorted(set(missing_nums)),
        missing_frequencies=sorted(set(missing_freqs)),
        hindi_script_present=has_devanagari,
        factual_grounding_score=grounding_score,
        warnings=warnings,
    )


if __name__ == "__main__":
    from src.rewriter import rewrite_patient_instructions

    sample = "Tab Paracetamol 500 mg TDS PC x 3 days, SOS fever."
    res = ResolutionResult(
        normalized_text="Tablet Paracetamol 500 mg three times daily after meals for 3 days, if needed for fever.",
        resolved_items=[],
        unrecognized_shorthand=[],
    )
    rew = rewrite_patient_instructions(sample, resolution=res)
    rep = verify_instructions(sample, res, rew)
    print(rep.model_dump_json(indent=2))