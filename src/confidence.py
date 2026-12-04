from typing import List
from pydantic import BaseModel, Field

from src.resolver import ResolutionResult
from src.rewriter import PatientInstructions
from src.verifier import VerificationReport


class ConfidenceAssessment(BaseModel):
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    needs_clinician_review: bool = Field(
        ...,
        description="True when confidence falls below threshold or critical safety/omission issues exist",
    )
    review_reasons: List[str] = Field(default_factory=list)


def score_confidence(
    resolution: ResolutionResult,
    instructions: PatientInstructions,
    verification: VerificationReport,
    threshold: float = 0.70,
    strict_omission_review: bool = False,
) -> ConfidenceAssessment:
    score = 1.0
    reasons: List[str] = []

    # 1. Ambiguous abbreviations in context
    ambiguous_terms = [item.abbreviation for item in resolution.resolved_items if item.is_ambiguous]
    if ambiguous_terms:
        unique_amb = list(dict.fromkeys(ambiguous_terms))
        penalty = min(0.35, 0.15 * len(unique_amb))
        score -= penalty
        reasons.append(f"Ambiguous abbreviation(s) detected: {', '.join(unique_amb)}")

    # 2. Unrecognized shorthand
    if resolution.unrecognized_shorthand:
        penalty = min(0.30, 0.15 * len(resolution.unrecognized_shorthand))
        score -= penalty
        reasons.append(f"Unrecognized shorthand: {', '.join(resolution.unrecognized_shorthand)}")

    # 3. Missing numbers/doses or frequency cues
    if verification.missing_numbers_or_doses:
        penalty = min(0.40, 0.20 * len(verification.missing_numbers_or_doses))
        score -= penalty
        reasons.append(
            f"Missing dose/number token(s): {', '.join(str(x) for x in verification.missing_numbers_or_doses)}"
        )

    if verification.missing_frequencies:
        penalty = min(0.35, 0.18 * len(verification.missing_frequencies))
        score -= penalty
        reasons.append(f"Missing frequency/timing cue(s): {', '.join(verification.missing_frequencies)}")

    # 4. Hindi script check & empty output check
    if not verification.hindi_script_present:
        score -= 0.15
        reasons.append("Hindi translation missing Devanagari script")

    if len(instructions.simple_english.strip()) < 15 or len(instructions.hindi.strip()) < 15:
        score -= 0.25
        reasons.append("Generated patient instructions are unusually short")

    final_score = round(max(0.0, min(1.0, score)), 3)

    below_threshold = final_score < threshold
    omission_override = strict_omission_review and (
        bool(verification.missing_numbers_or_doses) or bool(verification.missing_frequencies)
    )
    needs_review = below_threshold or omission_override

    if below_threshold:
        reasons.insert(0, f"Confidence ({final_score:.2f}) below threshold ({threshold:.2f})")

    return ConfidenceAssessment(
        confidence_score=final_score,
        needs_clinician_review=needs_review,
        review_reasons=reasons,
    )