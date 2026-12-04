# Model Card: Offline Clinical Shorthand Resolver & Patient Instruction Rewriter

## Model Details
- **Base Model & Runtime:** llama3.2:3b (3B parameters, quantized) served locally via **Ollama** (127.0.0.1:11434), augmented with a deterministic Indian clinical lexicon (data/indian_dosing_lexicon.json) and Python verification guardrails.
- **Architecture:** Two-stage JSON pipeline (src/resolver.py -> src/rewriter.py) followed by rule-based verification (src/verifier.py) and confidence routing (src/confidence.py).
- **Languages:** Clinical English shorthand -> Simple English + Hindi (Devanagari script).

## Intended Use & Users
- **Intended Use:** On-premise drafting assistant for clinicians and discharge coordinators to expand Indian dosing shorthand (OD, BD, TDS, QID, HS, SOS, PRN, AC, PC, STAT) into patient-friendly instructions prior to mandatory clinician sign-off.
- **Out-of-Scope Use:** Autonomous patient dosing, unreviewed distribution to patients, emergency triage, or processing real identifiable patient records outside DPDP Act controls.

## Data & Privacy (DPDP Act Alignment)
- **Zero External Egress:** All inference runs locally on-premise; no patient or clinical data is transmitted to external APIs.
- **Evaluation Data:** Tested on synthetic, de-identified discharge notes (data/test_set_100.jsonl) and compared against published MeDAL abbreviation baselines (Wen et al., 2020; Nezhad et al., 2025).

## Measured Results & Safety Guardrails
- **Run 2 Benchmark (CLIN-001 to CLIN-010, Local CPU):** Average Flesch-Kincaid grade 4.96, factual grounding score 0.900, confidence score 0.809, Hindi Devanagari presence 1.00, and clinician review routing rate 0.50 (45.71s average latency per note).
- **Human-in-the-Loop Routing:** Outputs with confidence_score < 0.75, context-ambiguous shorthand (OD eye vs. oral), or any missing numeric/frequency cue are flagged CLINICIAN REVIEW REQUIRED.

## Known Limitations
- **No Weight Fine-Tuning:** Uses llama3.2:3b out-of-the-box via Ollama with lexicon and rule-based guardrails rather than fine-tuned weights; fine-tuning on clinician-reviewed data is noted as future work.
- **CPU Inference Speed & Verifier Conservatism:** Sequential two-stage generation on CPU averages 45.71s per note, and exact cue/number matching can flag valid paraphrases for human review.
- **Mandatory Clinician Review:** Cannot check drug interactions or clinical appropriateness; clinician sign-off is mandatory before reaching any patient.