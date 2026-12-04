# Technical Report: On-Premise Small Language Models for Clinical Discharge Instructions

**Track:** Job Position 3 — AI Engineer Trainee – Small Language Models (Healthcare)  
**Submission Date:** 4 December 2026  

---

## 1. Privacy & Architecture (DPDP Act Alignment)
To keep sensitive health data on local hospital servers without external network egress, the pipeline runs locally on localhost (127.0.0.1:11434) using **Ollama** (llama3.2:3b) and modular Python components (src/resolver.py, src/rewriter.py, src/verifier.py, src/confidence.py) with a **Streamlit** clinician-review UI (app.py). Zero external API calls are made during inference, aligning the workflow with India's Digital Personal Data Protection (DPDP) Act data-minimization and on-premise storage requirements.

## 2. Indian Clinical Shorthand & Two-Stage Design
- **Stage 1 — Context-Aware Abbreviation Resolution (src/resolver.py):** Scans notes against a structured Indian clinical lexicon (data/indian_dosing_lexicon.json covering OD, BD, BID, TDS, TID, QID, HS, SOS, PRN, AC, PC, STAT, plus HTN, T2DM, NBM, Gtt) and prompts llama3.2:3b (temperature=0.0) to disambiguate shorthand in context, flagging genuine multi-sense ambiguity (e.g., OD as once daily vs. right eye; HS as at bedtime vs. half strength).
- **Stage 2 — Bilingual Patient Rewriting (src/rewriter.py):** Rewrites the resolved note into plain-language **Simple English** and **Devanagari Hindi** (temperature=0.1) under explicit rules prohibiting added clinical facts or dropped dosages, frequencies, meal timings, and durations.
- **Stage 3 — Verification & Confidence Routing (src/verifier.py, src/confidence.py):** Runs deterministic checks on readability, numeric dose retention, frequency-cue retention, and Devanagari Unicode script (\u0900-\u097F), routing uncertain outputs (confidence_score < 0.75 or any missing dose/frequency token) to clinician review.

## 3. Benchmarking & Evaluation Methodology
We evaluate on synthetic, de-identified discharge notes (data/test_set_100.jsonl, generated via scripts/generate_dataset.py) and compare against published GPT-4 / LLaMA baselines on **MeDAL** (Wen et al., ClinicalNLP 2020; Nezhad et al., 2025) across:
- **Readability:** Flesch-Kincaid grade level and reading ease on Simple English outputs (targeting < 9.0 grade level).
- **Factual Consistency & Omissions:** Retention of numeric doses/durations, dosing frequencies, and Hindi Devanagari script.
- **Confidence & Clinician Handoff:** Threshold-based routing (score < 0.75 or any missing dose/frequency token) to human review.

| System / Evaluation | Setting | Key Metrics | Notes |
| :--- | :--- | :--- | :--- |
| **ELECTRA (Wen et al., 2020)** | MeDAL full benchmark (published baseline) | **84.19%** disambiguation accuracy | Fine-tuned encoder on PubMed abbreviations |
| **GPT-4 (Nezhad et al., 2025)** | MeDAL 500-sample subset (published baseline) | **83.2%** zero-shot / **88.2%** few-shot | Cloud frontier LLM reference (not run locally) |
| **LLaMA-3 7B (Nezhad et al., 2025)** | MeDAL 500-sample subset (published baseline) | **58.0%** zero-shot | Open 7B zero-shot reference without Indian lexicon |
| **LLaMA-2 7B (Nezhad et al., 2025)** | MeDAL 500-sample subset (published baseline) | **46.4%** zero-shot | Open 7B zero-shot reference |
| **Our llama3.2:3b — Run 1 (Pre-Tuning)** | Local CPU (CLIN-001 to CLIN-010, 321.47s total) | FK Grade **4.72**; Grounding **0.405**; Conf **0.343**; Review Rate **1.00** | Initial 10-item run (avg_latency_sec = 32.15s, hindi_devanagari_rate = 0.0) |
| **Our llama3.2:3b — Run 2 (Post-Tuning)** | Local CPU (CLIN-001 to CLIN-010, 457.11s total) | FK Grade **4.96**; Grounding **0.900**; Conf **0.809**; Review Rate **0.50** | avg_latency_sec = 45.71s; hindi_devanagari_rate = 1.0; missing_number_rate = 0.3; missing_frequency_rate = 0.2 |

## 4. Error Analysis, Iteration & Failure Modes
- **Run 1 vs. Run 2 Progression (data/benchmark_results.json):** In Run 1 (32.15s average latency), tight token caps caused truncated Devanagari JSON outputs (hindi_devanagari_rate = 0.0, missing_frequency_rate = 1.0, avg_factual_grounding_score = 0.405) and routed 10/10 notes to review. After increasing token budgets, adding _extract_json_obj, enforcing Devanagari output, and refining ambiguity flags, Run 2 improved avg_factual_grounding_score from 0.405 to 0.900, hindi_devanagari_rate from 0.0 to 1.0, avg_confidence_score from 0.343 to 0.809, missing_frequency_rate from 1.0 to 0.2, and reduced clinician_review_rate to 0.50 (5/10 items flagged).
- **Item-Level Issues Observed in Run 2 (CLIN-001 to CLIN-010):**
  - **Missing numeric tokens (missing_number_rate = 0.3):** Number 3 in CLIN-001 (grounding = 0.80, conf = 0.65) and number 5 in CLIN-007 (grounding = 0.80, conf = 0.80) and CLIN-008 (grounding = 0.60, conf = 0.32) were not matched in the rewritten output.
  - **Missing frequency cues (missing_frequency_rate = 0.2):** Cues for SOS in CLIN-006 (conf = 0.82) and PRN in CLIN-008 (conf = 0.32) were flagged as missing, and both were routed to clinician review.
  - **Readability outlier (CLIN-003):** Reached an FK grade of 11.96 (grounding = 1.0, conf = 1.0), triggering a complexity warning even though numeric and frequency checks passed.
  - **Clean sign-off cases:** CLIN-002, CLIN-005, CLIN-009, and CLIN-010 achieved factual_grounding_score = 1.0 with zero warnings and needs_clinician_review = false (CLIN-004 had grounding = 1.0 and zero warnings but was routed to review due to ambiguity flags on OD, HS, AC, PC).
- **Unfixed Limitations & No Weight Fine-Tuning:**
  1. **CPU Inference Latency:** Two sequential 3B JSON calls per note averaged 45.71s in Run 2 (31.01s to 66.81s per item; 4571.0s estimated for 100 items on CPU) without GPU acceleration.
  2. **Lexical Matching & Paraphrase Sensitivity:** Substring/numeric checks in verifier.py can flag paraphrased cues or numbers not matched verbatim, and CLIN-003 shows readability can still exceed a 13-year-old level on denser notes.
  3. **Out-of-the-Box SLM & Mandatory Clinician Sign-Off:** No model weights were fine-tuned in this version (fine-tuning such as LoRA/QLoRA on clinician-verified data is left as future work), and the system cannot check drug interactions or clinical appropriateness; clinician review remains mandatory before any output reaches a patient.

## 5. Disclosure of AI Coding Tools & Data Provenance
- **Data Provenance:** All test notes in data/test_set_100.jsonl and app.py are 100% synthetic and de-identified; zero real patient records were used. External metrics are clearly labeled published literature baselines (Wen et al., 2020; Nezhad et al., 2025).
- **AI Assistance Disclosure:** Gemini was used to assist with initial modular Python scaffolding (src/, scripts/, app.py), regex verification helpers, and documentation drafts. All code, prompts, rules, and local Ollama benchmark runs were reviewed, executed, and verified by the author.