# Offline Clinical Shorthand Resolver & Patient Instruction Rewriter

An on-premise Small Language Model (SLM) application built for **Job Position 3: AI Engineer Trainee – Small Language Models (Healthcare)**. It runs locally via **Ollama** (`llama3.2:3b`) with no external API calls, expanding Indian discharge-summary shorthand (`OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`, `AC`, `PC`, `STAT`) into Simple English and Devanagari Hindi instructions with automated safety verification and human-in-the-loop clinician review routing.

## Project Structure

```text
slm-healthcare-discharge/
├── .streamlit/
│   └── config.toml                # Light theme & offline telemetry-free UI config
├── data/
│   ├── indian_dosing_lexicon.json # Indian prescription shorthand & Hindi dictionary
│   ├── test_set_100.jsonl         # 100 synthetic de-identified clinical test notes
│   └── benchmark_results.json     # Quantitative evaluation & reference baselines
├── src/
│   ├── resolver.py                # Stage 1: Context-aware abbreviation resolution
│   ├── rewriter.py                # Stage 2: Simple English + Hindi instruction rewriter
│   ├── verifier.py                # Readability, numeric/frequency retention & script checks
│   └── confidence.py              # Confidence scoring & clinician review routing
├── scripts/
│   ├── generate_dataset.py        # Reproducible 100-item synthetic dataset generator
│   └── run_benchmark.py           # Batch evaluation, latency logger & baseline comparison
├── app.py                         # Offline Streamlit clinician-review demo
├── REPORT.md                      # Technical report (up to 4 pages)
├── MODEL_CARD.md                  # One-page model card
└── requirements.txt               # Python dependencies