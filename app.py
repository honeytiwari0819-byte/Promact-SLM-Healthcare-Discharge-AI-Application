import json
from pathlib import Path
import streamlit as st

from src.confidence import score_confidence
from src.resolver import resolve_abbreviations
from src.rewriter import rewrite_patient_instructions
from src.verifier import verify_instructions


st.set_page_config(
    page_title="Offline Clinical Shorthand & Patient Instruction Assistant",
    layout="wide",
)

SAMPLE_NOTES = {
    "Standard Indian Dosing (TDS / PC / SOS)": (
        "Tab Paracetamol 500 mg TDS PC x 3 days, Tab Atorvastatin 10 mg HS, SOS fever above 100.4 F."
    ),
    "Ambiguous Shorthand (Eye Drop OD vs Tab OD)": (
        "Gtt Moxifloxacin 0.5% 1 drop OD x 7 days; Tab Metformin 500 mg BD AC x 30 days."
    ),
    "Diabetes & Hypertension Follow-up": (
        "Tab Amlodipine 5 mg OD PC, Tab Glimepiride 1 mg OD before breakfast, NBM after midnight for fasting blood sugar."
    ),
}

st.title("On-Premise Clinical Abbreviation Resolver & Patient Rewriter")
st.caption(
    "Runs 100% locally via Ollama • Synthetic/de-identified data only • "
    "Human-in-the-loop review required for uncertain outputs"
)

with st.sidebar:
    st.header("Local Model & Routing")
    model_name = st.text_input("Ollama Model", value="llama3.2:3b")
    confidence_threshold = st.slider(
        "Clinician Review Threshold",
        min_value=0.30,
        max_value=0.95,
        value=0.70,
        step=0.05,
    )
    strict_omission_review = st.checkbox(
        "Always flag missing dose/frequency cues",
        value=False,
    )
    preset_key = st.selectbox("Sample Synthetic Notes", list(SAMPLE_NOTES.keys()))
    if st.button("Load Sample Note"):
        st.session_state["discharge_input"] = SAMPLE_NOTES[preset_key]

    dataset_file = Path(__file__).resolve().parent / "data" / "test_set_100.jsonl"
    if dataset_file.exists():
        lines = [
            json.loads(line)
            for line in dataset_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        selected_id = st.selectbox("Or Pick from 100-Item Test Set", [r["id"] for r in lines])
        if st.button("Load Test Case"):
            match = next((r for r in lines if r["id"] == selected_id), None)
            if match:
                st.session_state["discharge_input"] = match["discharge_note"]

default_text = st.session_state.get(
    "discharge_input", SAMPLE_NOTES["Standard Indian Dosing (TDS / PC / SOS)"]
)
discharge_text = st.text_area(
    "Discharge Summary Shorthand (Synthetic / De-identified)",
    value=default_text,
    height=120,
)

if st.button("Process Discharge Note", type="primary"):
    if not discharge_text.strip():
        st.warning("Please enter a synthetic discharge summary note first.")
    else:
        with st.spinner("Running local resolution, rewriting, and safety checks..."):
            resolution = resolve_abbreviations(discharge_text, model=model_name)
            instructions = rewrite_patient_instructions(
                discharge_text, resolution=resolution, model=model_name
            )
            verification = verify_instructions(discharge_text, resolution, instructions)
            st.session_state["last_result"] = {
                "resolution": resolution,
                "instructions": instructions,
                "verification": verification,
            }

last_result = st.session_state.get("last_result")
if last_result:
    resolution = last_result["resolution"]
    instructions = last_result["instructions"]
    verification = last_result["verification"]
    confidence = score_confidence(
        resolution,
        instructions,
        verification,
        threshold=confidence_threshold,
        strict_omission_review=strict_omission_review,
    )

    # Top status banner for human-in-the-loop safety
    if confidence.needs_clinician_review:
        st.error(
            f"CLINICIAN REVIEW REQUIRED — Confidence Score: {confidence.confidence_score:.2f} "
            f"(Threshold: {confidence_threshold:.2f})"
        )
    else:
        st.success(
            f"READY FOR CLINICIAN SIGN-OFF — Confidence Score: {confidence.confidence_score:.2f} "
            f"(Threshold: {confidence_threshold:.2f})"
        )

    if confidence.review_reasons:
        st.markdown("**Routing / Safety Reasons:**")
        for r in confidence.review_reasons:
            st.write(f"- {r}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Resolved Abbreviations")
        if resolution.resolved_items:
            st.dataframe(
                [item.model_dump() for item in resolution.resolved_items],
                use_container_width=True,
            )
        else:
            st.info("No lexicon abbreviations matched.")
        st.markdown("**Normalized Text:**")
        st.write(resolution.normalized_text)

    with col2:
        st.subheader("2. Patient Instructions")
        st.markdown("**Simple English:**")
        st.write(instructions.simple_english)
        st.markdown("**Hindi (हिन्दी):**")
        st.write(instructions.hindi)
        if instructions.key_medications_summary:
            st.markdown("**Key Medication Timings:**")
            for med in instructions.key_medications_summary:
                st.write(f"- {med}")

    st.subheader("3. Readability & Grounding Checks")
    m1, m2, m3 = st.columns(3)
    m1.metric("Flesch-Kincaid Grade", verification.flesch_kincaid_grade)
    m2.metric("Flesch Reading Ease", verification.flesch_reading_ease)
    m3.metric("Grounding Score", verification.factual_grounding_score)

    if verification.warnings:
        st.warning("Verification Warnings:")
        for w in verification.warnings:
            st.write(f"- {w}")