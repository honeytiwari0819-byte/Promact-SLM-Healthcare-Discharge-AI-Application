import json
import logging
import time
from pathlib import Path
from typing import Dict, List

from src.confidence import score_confidence
from src.resolver import resolve_abbreviations
from src.rewriter import rewrite_patient_instructions
from src.verifier import verify_instructions


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark")

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "test_set_100.jsonl"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "benchmark_results.json"

PUBLISHED_BASELINES: Dict = {
    "note": "Published literature reference baselines on MeDAL abbreviation disambiguation (not live API runs)",
    "medal_electra_finetuned_acc": 0.8419,
    "medal_500_gpt4_zeroshot_acc": 0.832,
    "medal_500_gpt4_fewshot_acc": 0.882,
    "medal_500_llama3_7b_zeroshot_acc": 0.580,
    "medal_500_llama2_7b_zeroshot_acc": 0.464,
    "citations": [
        "Wen et al. (ClinicalNLP 2020) - MeDAL dataset & ELECTRA fine-tuned baseline",
        "Nezhad et al. (2025) - Zero-shot/few-shot GPT-4 and LLaMA evaluations on 500 MeDAL samples",
    ],
}


def load_test_set(path: Path = DATA_PATH) -> List[Dict]:
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_benchmark(model: str = "llama3.2:3b", limit: int = 10) -> Dict:
    bench_start = time.perf_counter()
    rows = load_test_set()[:limit]
    logger.info("=== BENCHMARK START | model=%s | items=%d ===", model, len(rows))

    records: List[Dict] = []
    latencies: List[float] = []
    grades: List[float] = []
    grounding_scores: List[float] = []
    confidences: List[float] = []
    review_flags = 0
    missing_num_cases = 0
    missing_freq_cases = 0
    hindi_ok_cases = 0

    for idx, row in enumerate(rows, start=1):
        item_id = row["id"]
        note = row["discharge_note"]
        t0 = time.perf_counter()
        logger.info("[%d/%d] START %s (%s)", idx, len(rows), item_id, row["category"])

        t_res = time.perf_counter()
        resolution = resolve_abbreviations(note, model=model)
        logger.info(
            "[%d/%d]   -> Stage 1 (Resolve) done in %.2fs | matched=%d",
            idx,
            len(rows),
            time.perf_counter() - t_res,
            len(resolution.resolved_items),
        )

        t_rew = time.perf_counter()
        instructions = rewrite_patient_instructions(note, resolution=resolution, model=model)
        logger.info(
            "[%d/%d]   -> Stage 2 (Rewrite) done in %.2fs",
            idx,
            len(rows),
            time.perf_counter() - t_rew,
        )

        verification = verify_instructions(note, resolution, instructions)
        confidence = score_confidence(resolution, instructions, verification)

        elapsed = time.perf_counter() - t0
        latencies.append(elapsed)
        grades.append(verification.flesch_kincaid_grade)
        grounding_scores.append(verification.factual_grounding_score)
        confidences.append(confidence.confidence_score)

        if confidence.needs_clinician_review:
            review_flags += 1
        if verification.missing_numbers_or_doses:
            missing_num_cases += 1
        if verification.missing_frequencies:
            missing_freq_cases += 1
        if verification.hindi_script_present:
            hindi_ok_cases += 1

        logger.info(
            "[%d/%d] END   %s | total=%.2fs | grade=%.2f | grounding=%.2f | conf=%.2f | review=%s",
            idx,
            len(rows),
            item_id,
            elapsed,
            verification.flesch_kincaid_grade,
            verification.factual_grounding_score,
            confidence.confidence_score,
            confidence.needs_clinician_review,
        )

        records.append(
            {
                "id": item_id,
                "category": row["category"],
                "latency_sec": round(elapsed, 2),
                "flesch_kincaid_grade": verification.flesch_kincaid_grade,
                "factual_grounding_score": verification.factual_grounding_score,
                "confidence_score": confidence.confidence_score,
                "needs_clinician_review": confidence.needs_clinician_review,
                "warnings": verification.warnings,
                "review_reasons": confidence.review_reasons,
            }
        )

    n = max(1, len(records))
    avg_lat = round(sum(latencies) / n, 2)
    est_100_sec = round(avg_lat * 100, 1)
    total_bench_sec = round(time.perf_counter() - bench_start, 2)

    summary = {
        "model": model,
        "num_items": len(records),
        "total_benchmark_sec": total_bench_sec,
        "avg_latency_sec": avg_lat,
        "estimated_100_items_sec": est_100_sec,
        "avg_flesch_kincaid_grade": round(sum(grades) / n, 2),
        "avg_factual_grounding_score": round(sum(grounding_scores) / n, 3),
        "avg_confidence_score": round(sum(confidences) / n, 3),
        "clinician_review_rate": round(review_flags / n, 3),
        "missing_number_rate": round(missing_num_cases / n, 3),
        "missing_frequency_rate": round(missing_freq_cases / n, 3),
        "hindi_devanagari_rate": round(hindi_ok_cases / n, 3),
        "published_reference_baselines": PUBLISHED_BASELINES,
        "records": records,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("=== BENCHMARK END | total_time=%.2fs | saved=%s ===", total_bench_sec, OUT_PATH)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return summary


if __name__ == "__main__":
    run_benchmark(limit=10)