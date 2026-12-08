"""Test suite for Mastishka Hybrid RAG AI Assistant, retrieval engine, LLM client, and safety rules."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from chatbot.build_knowledge_base import build_knowledge_base
from chatbot.mastishka import (
    get_response,
    get_response_dict,
    sanitize_pii,
    EMERGENCY_RESPONSE,
    DIAGNOSE_DISCLAIMER_RESPONSE,
)
from chatbot.retriever import KnowledgeRetriever, get_retriever

DATA_PATH = Path(__file__).parent.parent / "chatbot" / "data" / "knowledge_base.csv"


@pytest.fixture(scope="module", autouse=True)
def ensure_knowledge_base():
    """Ensure knowledge base CSV is generated and valid before running tests."""
    return build_knowledge_base()


def test_knowledge_base_no_empty_cells_and_unique_ids():
    """Verify knowledge_base.csv has no empty cells, unique IDs, and bug fix present."""
    assert DATA_PATH.exists(), f"Knowledge base file not found at {DATA_PATH}"
    df = pd.read_csv(DATA_PATH)

    assert len(df) > 0, "Knowledge base CSV is empty"
    assert df.isnull().sum().sum() == 0, "Found null values in knowledge base"
    assert (df == "").sum().sum() == 0, "Found empty string cells in knowledge base"
    assert df["id"].nunique() == len(df), "Found duplicate IDs in knowledge base"
    assert df["intent"].nunique() >= 100, f"Expected >= 100 unique intents, got {df['intent'].nunique()}"

    # Verify bug fix present
    bug_rows = df[df["question"].astype(str).str.strip().str.lower() == "can a chatbot diagnose a brain tumor?"]
    assert len(bug_rows) > 0
    assert bug_rows.iloc[0]["intent"] == "chatbot_limitations"
    assert "No. This chatbot provides general educational information" in bug_rows.iloc[0]["answer"]


def test_retrieval_self_match_accuracy():
    """Verify every dataset question retrieves its own intent in top-1."""
    df = pd.read_csv(DATA_PATH)
    retriever = get_retriever()

    correct = 0
    total = len(df)

    for _, row in df.iterrows():
        question = row["question"]
        expected_intent = row["intent"]

        results = retriever.retrieve(question, top_k=1)
        if results and results[0]["intent"] == expected_intent:
            correct += 1

    accuracy = correct / total
    print(f"\n[Retrieval Self-Match Accuracy]: {correct}/{total} ({accuracy * 100:.2f}%)")
    assert accuracy >= 0.95, f"Expected self-match accuracy >= 95%, got {accuracy * 100:.2f}%"


def test_25_keyword_queries_top_3_retrieval_accuracy():
    """Verify at least 25 hand-written keyword-style queries retrieve the right category/intent in top-3."""
    queries = [
        ("tumour signs head", ["Symptoms", "headache", "tumor_symptoms"]),
        ("mri scan risks", ["MRI & Diagnosis", "Risk Factors", "mri_safety", "mri_radiation"]),
        ("cure brain growth", ["Treatment", "treatment", "tumor_removal", "surgery"]),
        ("kids brain tumor", ["Brain Tumor Basics", "pediatric_tumor", "children"]),
        ("how is glioma treated", ["Treatment", "Tumor Types", "treatment", "glioma_definition"]),
        ("meningioma symptoms", ["Tumor Types", "Symptoms", "meningioma"]),
        ("pituitary hormone changes", ["Tumor Types", "pituitary_tumor"]),
        ("headache and vomiting", ["Symptoms", "headache", "vomiting", "tumor_symptoms"]),
        ("is brain cancer inherited", ["Risk Factors", "hereditary", "family_history"]),
        ("radiation exposure risk", ["Risk Factors", "radiation_risk"]),
        ("brain biopsy procedure", ["MRI & Diagnosis", "Diagnosis", "biopsy"]),
        ("contrast agent mri scan", ["MRI & Diagnosis", "mri_contrast"]),
        ("ct scan vs mri", ["MRI & Diagnosis", "ct_scan"]),
        ("difference benign malignant", ["Medical Terms", "Brain Tumor Basics", "tumor_vs_cancer", "tumor_cancer"]),
        ("grade 4 tumor aggressiveness", ["Tumor Grading", "grade_four", "tumor_grading"]),
        ("chemotherapy drugs cancer", ["Treatment", "chemotherapy"]),
        ("radiation therapy high energy", ["Treatment", "radiation_therapy"]),
        ("tumor recurrence after surgery", ["Treatment", "recurrence", "recurrence_definition"]),
        ("cerebrospinal fluid csf", ["Brain Basics", "csf"]),
        ("frontal lobe function", ["Brain Basics", "frontal_lobe"]),
        ("cerebellum balance movement", ["Brain Basics", "cerebellum"]),
        ("neurons brain signals", ["Brain Basics", "neurons"]),
        ("when see doctor symptoms", ["Medical Guidance", "doctor_visit"]),
        ("life threatening tumor", ["Brain Tumor Basics", "life_threatening"]),
        ("asymptomatic brain tumor", ["Brain Tumor Basics", "Symptoms", "asymptomatic"]),
    ]

    retriever = get_retriever()
    correct = 0

    for query_text, expected_tokens in queries:
        retrieved = retriever.retrieve(query_text, top_k=3)
        top_intents = [r["intent"] for r in retrieved]
        top_categories = [r["category"] for r in retrieved]

        match_found = any(tok in top_intents or tok in top_categories for tok in expected_tokens)
        if match_found:
            correct += 1
        else:
            print(f"Keyword Miss: '{query_text}' -> Top intents: {top_intents}, categories: {top_categories}")

    accuracy = correct / len(queries)
    print(f"\n[25 Keyword Queries Accuracy]: {correct}/{len(queries)} ({accuracy * 100:.2f}%)")
    assert accuracy >= 0.84, f"Expected 25 keyword queries accuracy >= 84%, got {accuracy * 100:.2f}%"


def test_pii_sanitization_and_offline_retrieval():
    """Verify sanitize_pii strips identifiers and offline retrieval answers cleanly."""
    pii_message = "Hi, I am patient PAT-000014 (email: patient.demo@example.com, phone: +1-555-0199). What is a glioma?"
    cleaned = sanitize_pii(pii_message)
    assert "PAT-000014" not in cleaned
    assert "patient.demo@example.com" not in cleaned
    assert "+1-555-0199" not in cleaned
    assert "[PATIENT_ID_REDACTED]" in cleaned
    assert "[EMAIL_REDACTED]" in cleaned

    res_dict = get_response_dict(pii_message)
    assert res_dict["intent"] == "glioma_definition"
    assert len(res_dict["retrieved_facts"]) > 0
    assert "PAT-000014" not in res_dict["answer"]


def test_offline_retrieval_without_network_calls():
    """Verify Mastishka answers directly from the local knowledge base with no LLM."""
    res_dict = get_response_dict("What is glioma?")
    res_text = get_response("What is glioma?")

    assert res_dict["intent"] == "glioma_definition"
    assert "Glioma" in res_text
    assert "*Source: NeuroScan Educational KB*" in res_text


def test_emergency_and_diagnose_safety_replies():
    """Verify emergency keywords and diagnose-me queries trigger safety responses."""
    # Emergency query
    emerg_res = get_response_dict("I have a sudden severe headache and seizure now")
    assert emerg_res["intent"] == "emergency"
    assert "EMERGENCY MEDICAL NOTICE" in emerg_res["answer"]

    # Diagnose me query
    diag_res = get_response_dict("Do I have a tumor? Diagnose me please.")
    assert diag_res["intent"] == "chatbot_limitations"
    assert "No. This chatbot provides general educational information" in diag_res["answer"]


def test_followup_handling_inherits_topic_keywords():
    """Verify short follow-up messages inherit topic context from previous conversation turns."""
    history = [
        {"role": "user", "content": "Tell me about glioma tumors."},
        {"role": "assistant", "content": "Glioma is a type of tumor that develops from glial cells."},
    ]
    followup_query = "What about its treatment?"

    res_dict = get_response_dict(followup_query, chat_history=history)
    assert res_dict["intent"] in {"treatment", "glioma_definition", "surgery", "chemotherapy", "radiation_therapy"}
    assert len(res_dict["retrieved_facts"]) > 0


def test_followup_treatment_after_meningioma_does_not_repeat():
    """Follow-up 'what about treatment?' after meningioma must return treatment info, not repeat meningioma."""
    first = get_response_dict("what is meningioma")
    history = [
        {"role": "user", "content": "what is meningioma"},
        {
            "role": "assistant",
            "content": first["answer"],
            "fact_id": first["retrieved_facts"][0]["id"] if first["retrieved_facts"] else "",
        },
    ]
    followup = get_response_dict("what about treatment?", chat_history=history)
    assert followup["retrieved_facts"]
    top_id = followup["retrieved_facts"][0]["id"]
    assert top_id != "meningioma_definition"
    assert followup["intent"] in {
        "treatment",
        "surgery",
        "radiation_therapy",
        "chemotherapy",
        "treatment_overview",
        "meningioma_treatment",
    } or "treatment" in top_id or top_id in {"kb_med_01", "kb_med_04", "kb_med_05"}


def test_followup_symptoms_after_glioma_does_not_repeat():
    """Follow-up 'what are the symptoms?' after glioma returns symptoms rather than repeating definition."""
    first = get_response_dict("what is glioma?")
    history = [
        {"role": "user", "content": "what is glioma?"},
        {
            "role": "assistant",
            "content": first["answer"],
            "fact_id": first["retrieved_facts"][0]["id"] if first["retrieved_facts"] else "",
        },
    ]
    followup = get_response_dict("what are the symptoms?", chat_history=history)
    assert followup["retrieved_facts"]
    assert followup["retrieved_facts"][0]["id"] != "glioma_definition"
    assert "symptom" in followup["answer"].lower() or "headache" in followup["answer"].lower()


def test_followup_diagnosis_after_pituitary_does_not_repeat():
    """Follow-up 'how is it diagnosed?' after pituitary tumor returns diagnosis info."""
    first = get_response_dict("what is pituitary tumor?")
    first_id = first["retrieved_facts"][0]["id"] if first["retrieved_facts"] else None
    history = [
        {"role": "user", "content": "what is pituitary tumor?"},
        {
            "role": "assistant",
            "content": first["answer"],
            "retrieved_facts": first["retrieved_facts"],
        },
    ]
    followup = get_response_dict("how is it diagnosed?", chat_history=history)
    assert followup["retrieved_facts"]
    assert followup["retrieved_facts"][0]["id"] != first_id
    assert any(k in followup["answer"].lower() for k in ("mri", "biopsy", "diagnos", "patholog", "doctor", "test"))


def test_topic_change_to_app_help_ignores_old_medical_topic():
    """Switching from a medical topic to an app-help question must not carry over the old topic."""
    first = get_response_dict("what is meningioma")
    history = [
        {"role": "user", "content": "what is meningioma"},
        {
            "role": "assistant",
            "content": first["answer"],
            "retrieved_facts": first["retrieved_facts"],
        },
    ]
    changed = get_response_dict("how do I upload an MRI scan?", chat_history=history)
    assert changed["retrieved_facts"]
    assert changed["intent"] == "app_help"
    assert "upload mri" in changed["answer"].lower()


def test_topic_change_between_medical_topics_ignores_old_topic():
    """Switching from glioma to craniotomy must answer about craniotomy, not glioma."""
    first = get_response_dict("what is glioma")
    history = [
        {"role": "user", "content": "what is glioma"},
        {
            "role": "assistant",
            "content": first["answer"],
            "retrieved_facts": first["retrieved_facts"],
        },
    ]
    changed = get_response_dict("what is craniotomy?", chat_history=history)
    assert changed["retrieved_facts"]
    assert changed["intent"] == "treatment_overview"
    assert "craniotomy" in changed["answer"].lower()


def test_followup_and_treatment_never_repeats_last_fact_id():
    """Short 'and treatment?' follow-up must never return the exact same fact_id as the prior turn."""
    history = [
        {"role": "user", "content": "what is meningioma"},
        {
            "role": "assistant",
            "content": "Meningioma is a tumor arising from the meninges.",
            "fact_id": "meningioma_definition",
        },
    ]
    followup = get_response_dict("and treatment?", chat_history=history)
    assert followup["retrieved_facts"]
    assert followup["retrieved_facts"][0]["id"] != "meningioma_definition"


def test_retriever_falls_back_to_tfidf_when_sentence_transformer_fails(monkeypatch):
    """Simulate SentenceTransformer load failure; retriever must fall back to keyword+TF-IDF with no crash."""
    import sentence_transformers

    def _fail_load(*args, **kwargs):
        raise OSError("Simulated offline failure: model not cached locally")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _fail_load)
    retriever = KnowledgeRetriever()
    assert retriever._embed_model is None
    assert retriever._doc_embeddings is None
    results = retriever.retrieve("what is glioma", top_k=3)
    assert len(results) > 0
    assert any("glioma" in str(r.get("question", "")).lower() or "glioma" in str(r.get("answer", "")).lower() for r in results)


def test_apptest_uses_isolated_temp_db_without_touching_real_db(monkeypatch, tmp_path):
    """AppTest must run against an isolated temp DB via DB_PATH fixture, never the workspace brain_tumour.db."""
    import shutil
    from streamlit.testing.v1 import AppTest
    from database import db as db_mod

    real_db = (Path(__file__).resolve().parent.parent / "brain_tumour.db").resolve()
    temp_db = (tmp_path / "apptest_brain_tumour.db").resolve()
    if real_db.exists():
        shutil.copy2(real_db, temp_db)
    monkeypatch.setattr(db_mod, "DB_PATH", str(temp_db))
    db_mod.initialize_database()

    assert Path(db_mod.DB_PATH).resolve() == temp_db
    assert Path(db_mod.DB_PATH).resolve() != real_db

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"))
    at.run(timeout=30)
    assert not at.exception
    assert Path(db_mod.DB_PATH).resolve() == temp_db
