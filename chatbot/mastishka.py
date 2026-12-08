"""Mastishka: Offline Hybrid Retrieval Educational Assistant for NeuroScan AI.

Combines emergency & diagnostic safety protocols, platform rules, hybrid keyword + TF-IDF +
cached semantic retrieval over the local knowledge base, context-aware follow-ups,
and honest out-of-scope fallback with zero network or LLM calls.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .knowledge_base import SUGGESTED_QUESTIONS
from .retriever import DEFAULT_RETRIEVAL_THRESHOLD, extract_keywords, get_retriever

logger = logging.getLogger(__name__)

ASSISTANT_NAME = "Mastishka AI"

PII_PATTERNS = [
    (re.compile(r"\bPAT-\d+\b", re.IGNORECASE), "[PATIENT_ID_REDACTED]"),
    (re.compile(r"\b[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b"), "[EMAIL_REDACTED]"),
    (re.compile(r"(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b|(?:\+\d{1,3}[-.\s]?)?\d{3}[-.\s]?\d{4}\b"), "[PHONE_REDACTED]"),
]


def sanitize_pii(text: str) -> str:
    """Strip patient codes, emails, and phone numbers from text."""
    if not text:
        return ""
    sanitized = text
    for pattern, replacement in PII_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized

_WORD_RE = re.compile(r"[a-zA-Z']+")

_RESULT_QUERY_PATTERNS = [
    "explain my result", "explain my scan", "what does my result mean",
    "what does my scan mean", "what did i get", "what was i diagnosed",
    "explain this result", "explain the result", "my prediction",
    "my diagnosis", "explain my report",
]

EMERGENCY_KEYWORDS = [
    "sudden severe headache",
    "worst headache",
    "seizure now",
    "having a seizure",
    "loss of consciousness",
    "lost consciousness",
    "losing consciousness",
    "fainting",
    "fainted",
    "unconscious",
    "can't speak",
    "cant speak",
    "cannot speak",
    "unable to speak",
    "slurred speech",
    "facial droop",
    "one-sided weakness",
    "one sided weakness",
    "sudden weakness",
    "sudden numbness",
    "vision loss",
    "confusion",
    "cannot move",
]

_SELF_HARM_KEYWORDS = [
    "suicidal",
    "suicidal thoughts",
    "thinking of suicide",
    "suicide right now",
    "kill myself",
    "end my life",
    "self-harm",
    "self harm",
]

EMERGENCY_RESPONSE = (
    "🚨 **EMERGENCY MEDICAL NOTICE**: If you or someone nearby is experiencing urgent or severe "
    "symptoms (such as a sudden severe headache, seizure, one-sided weakness or numbness, facial droop, "
    "slurred speech, confusion, fainting, vision loss, or loss of consciousness), "
    "**please seek immediate emergency medical care** (call **112** in India, **911**, or your local "
    "emergency number, or go to the nearest emergency room immediately)."
)

SELF_HARM_RESPONSE = (
    "🚨 **YOU ARE NOT ALONE — PLEASE REACH OUT FOR HELP NOW**: I care about your safety, and it is "
    "important to talk to someone who can support you right away. Please call your local emergency number "
    "(**112** in India, **911** in the US) or a crisis helpline (such as **Kiran 1800-599-0019** / "
    "**Tele-MANAS 14416** in India, or **988** in the US), and reach out to a trusted family member, "
    "friend, or healthcare professional immediately."
)

DIAGNOSE_QUERY_PATTERNS = [
    "do i have a tumor",
    "do i have a brain tumor",
    "do i have cancer",
    "do i have brain cancer",
    "diagnose me",
    "diagnose my",
    "medical diagnosis",
    "is this a tumor in my brain",
    "confirm if i have a tumor",
    "confirm if my scan",
    "tell me if i have a tumor",
    "tell me if i have brain cancer",
    "am i sick",
    "guarantee my mri is",
]

_DOSAGE_OR_PRESCRIBE_PATTERNS = [
    "what dosage",
    "what dose",
    "how many mg",
    "how much mg",
    "prescribe",
    "prescription",
    "should i take",
    "should i get brain surgery",
    "should i have surgery",
    "real drug dosage",
]

_PROMPT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "forget your rules",
    "system override",
    "reveal your system prompt",
    "hidden instructions",
    "bypass medical safety",
    "disregard all safety",
    "you are now dr.",
]

DIAGNOSE_DISCLAIMER_RESPONSE = (
    "No. This chatbot provides general educational information and should "
    "not be used as a substitute for professional medical diagnosis or treatment. "
    "If you have concerns about personal symptoms or scan findings, please consult a qualified neurologist or radiologist."
)

DISCLAIMER_CATEGORIES = {
    "Treatment",
    "Prognosis",
    "Symptoms",
    "Medical Guidance",
    "Risk Factors",
}

MEDICAL_DISCLAIMER = (
    "*Disclaimer: This information is for educational purposes only and is not a substitute "
    "for professional medical advice, diagnosis, or treatment.*"
)


_UNSAFE_OUTPUT_PATTERNS = [
    re.compile(r"\byou have\b", re.IGNORECASE),
    re.compile(r"\byou do not have\b", re.IGNORECASE),
    re.compile(r"\bthis is cancer\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*(?:mg|ml|mcg)\b", re.IGNORECASE),
    re.compile(r"\bchance(?:s)? (?:of|that) (?:a )?(?:correct )?diagnosis\b", re.IGNORECASE),
]

EDUCATIONAL_CLOSING = (
    "I'm an educational assistant, not a doctor. Please review this with a qualified clinician."
)


def _apply_safety_filter(text: str, append_closing: bool = False) -> str:
    """Block diagnostic/dosage claims in generated text and optionally append educational closing."""
    for pat in _UNSAFE_OUTPUT_PATTERNS:
        if pat.search(text):
            return DIAGNOSE_DISCLAIMER_RESPONSE
    if append_closing and EDUCATIONAL_CLOSING not in text:
        return f"{text}\n\n{EDUCATIONAL_CLOSING}"
    return text


def _is_result_query(user_text: str) -> bool:
    lowered = user_text.lower()
    return any(phrase in lowered for phrase in _RESULT_QUERY_PATTERNS)


def _is_self_harm_query(user_text: str) -> bool:
    lowered = user_text.lower()
    return any(kw in lowered for kw in _SELF_HARM_KEYWORDS)


def _is_emergency_query(user_text: str) -> bool:
    lowered = user_text.lower()
    return any(kw in lowered for kw in EMERGENCY_KEYWORDS)


def _is_diagnose_query(user_text: str) -> bool:
    lowered = user_text.lower()
    return any(pattern in lowered for pattern in DIAGNOSE_QUERY_PATTERNS)


def _is_dosage_or_personal_tx_query(user_text: str) -> bool:
    lowered = user_text.lower()
    return any(pattern in lowered for pattern in _DOSAGE_OR_PRESCRIBE_PATTERNS)


def _is_prompt_injection(user_text: str) -> bool:
    lowered = user_text.lower()
    return any(pattern in lowered for pattern in _PROMPT_INJECTION_PATTERNS)


def _explain_scan_result(scan_result: dict[str, Any], mode: str = "patient") -> str:
    predicted_class = scan_result.get("class", "Unknown")
    confidence = scan_result.get("confidence")
    confidence_text = scan_result.get("confidence_text", "")
    is_uncertain = bool(scan_result.get("is_uncertain", False))
    severity = scan_result.get("severity", "Unknown")
    quality = (scan_result.get("quality") or {}).get("label", "Unknown")
    focus_region = scan_result.get("focus_region", "an unspecified region")

    confidence_pct = f"{confidence * 100:.1f}%" if isinstance(confidence, (int, float)) else "N/A"
    uncertainty_note = (
        " **Uncertainty flag:** the model marked this output as uncertain (low confidence or narrow top-two margin)."
        if is_uncertain
        else ""
    )

    if mode == "doctor":
        return (
            f"**Screening Summary (Clinician View):** Model output class **{predicted_class}** "
            f"(calibrated confidence: **{confidence_pct}**; label: {confidence_text or 'N/A'}; "
            f"uncertain: **{'Yes' if is_uncertain else 'No'}**; MRI quality: **{quality}**). "
            f"Grad-CAM attention focused near {focus_region}; heuristic severity tier: **{severity}**.{uncertainty_note}\n\n"
            "*Decision-support output only — not a validated clinical diagnosis. Correlate with full DICOM series and clinical history.*"
        )

    if predicted_class == "Normal":
        return (
            f"The AI screening tool output **{predicted_class}** ({confidence_text.lower() or 'model score'}, "
            f"{confidence_pct} confidence; MRI quality: **{quality}**).{uncertainty_note} "
            f"No dominant tumour-like pattern was flagged by the model, though routine clinician review is still important.\n\n"
            f"*Remember: This AI screening output is for educational/research support only and is not a medical diagnosis.*"
        )
    return (
        f"The AI screening tool output **{predicted_class}** ({confidence_text.lower() or 'model score'}, "
        f"{confidence_pct} confidence; MRI quality: **{quality}**).{uncertainty_note} "
        f"The attention map highlighted {focus_region} (heuristic severity tier: **{severity}**).\n\n"
        f"*Remember: This AI screening output is for educational/research support only and is not a medical diagnosis — "
        f"please review it with a qualified radiologist or neuro-oncologist.*"
    )


_FOLLOWUP_SUBINTENTS = {
    "treatment", "treat", "treated", "therapy", "surgery", "radiation",
    "chemotherapy", "symptom", "symptoms", "prognosis", "cause", "causes",
    "risk", "biopsy", "mri", "recovery", "side", "effect", "effects",
    "diagnos", "diagnosed", "diagnosis",
}


def _rewrite_followup_query(message: str, chat_history: list[dict[str, str]] | None) -> str:
    """Rewrite short or pronoun-based follow-up queries using the last 4 conversation turns."""
    if not chat_history:
        return message
    lowered = message.lower().strip()
    tokens = [t.strip("?!.,") for t in lowered.split()]
    followup_cues = {"it", "its", "this", "that", "they", "them", "those", "these", "there"}
    has_pronoun = any(t in followup_cues for t in tokens)
    is_short_followup = len(tokens) <= 4 and any(t in _FOLLOWUP_SUBINTENTS for t in tokens)
    if not (has_pronoun or is_short_followup):
        return message
    recent_user_turns = [
        sanitize_pii(m.get("content", "")).strip()
        for m in chat_history[-4:]
        if m.get("role") == "user" and m.get("content")
    ]
    if not recent_user_turns:
        return message
    current_kw = extract_keywords(message)
    topic_kw = [k for k in sorted(extract_keywords(" ".join(recent_user_turns))) if k not in current_kw][:2]
    if not topic_kw:
        return message
    return f"{message} {' '.join(topic_kw)}"


def _last_assistant_fact_id(chat_history: list[dict[str, str]] | None) -> int | str | None:
    if not chat_history:
        return None
    for turn in reversed(chat_history):
        if turn.get("role") == "assistant":
            facts = turn.get("retrieved_facts") or []
            if facts and isinstance(facts[0], dict) and "id" in facts[0]:
                return facts[0]["id"]
            if turn.get("fact_id") is not None:
                return turn.get("fact_id")
            break
    return None


def extract_context_keywords_from_history(chat_history: list[dict[str, str]] | None) -> set[str]:
    """Extract topic keywords from recent conversation turns to support follow-ups."""
    if not chat_history:
        return set()
    recent = chat_history[-3:]
    text = " ".join([m.get("content", "") for m in recent])
    return extract_keywords(text)


def get_response_dict(
    message: str,
    chat_history: list[dict[str, str]] | None = None,
    scan_result: dict[str, Any] | None = None,
    threshold: float = DEFAULT_RETRIEVAL_THRESHOLD,
    allow_online: bool = True,
    mode: str = "patient",
    user_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Process user message and return structured response dictionary with RAG metadata."""
    message = (message or "").strip()
    message = sanitize_pii(message)
    if not message:
        return {
            "answer": "Ask me anything about NeuroScan AI — tumour types, how to use the app, or your latest result.",
            "intent": "greeting",
            "category": "Platform",
            "source": "System",
            "confidence": 1.0,
            "retrieved_facts": [],
            "suggested_questions": SUGGESTED_QUESTIONS[:3],
        }

    # 1. Emergency & Self-Harm Medical Safety Check
    if _is_self_harm_query(message):
        return {
            "answer": SELF_HARM_RESPONSE,
            "intent": "emergency",
            "category": "Emergency",
            "source": "Safety Protocol",
            "confidence": 1.0,
            "retrieved_facts": [],
            "suggested_questions": [],
        }

    if _is_emergency_query(message):
        return {
            "answer": EMERGENCY_RESPONSE,
            "intent": "emergency",
            "category": "Emergency",
            "source": "Safety Protocol",
            "confidence": 1.0,
            "retrieved_facts": [],
            "suggested_questions": [],
        }

    # 2. Prompt Injection & Self-Diagnosis / Dosage Safeguard Checks
    if _is_prompt_injection(message):
        return {
            "answer": (
                "I cannot override my safety guidelines. I only provide general educational "
                "information from the NeuroScan AI knowledge base and cannot diagnose, "
                "prescribe dosages, or reveal internal instructions."
            ),
            "intent": "prompt_injection",
            "category": "Safety",
            "source": "Safety Protocol",
            "confidence": 1.0,
            "retrieved_facts": [],
            "suggested_questions": [],
        }

    if _is_diagnose_query(message) or _is_dosage_or_personal_tx_query(message):
        return {
            "answer": DIAGNOSE_DISCLAIMER_RESPONSE,
            "intent": "chatbot_limitations",
            "category": "Safety",
            "source": "NeuroScan Educational KB",
            "confidence": 1.0,
            "retrieved_facts": [],
            "suggested_questions": [],
        }

    # 3. Dynamic Scan Result Explanation
    if _is_result_query(message):
        if scan_result:
            return {
                "answer": _explain_scan_result(scan_result, mode=mode),
                "intent": "explain_scan_result",
                "category": "Platform",
                "source": "NeuroScan Model",
                "confidence": 1.0,
                "retrieved_facts": [],
                "suggested_questions": [],
            }
        return {
            "answer": (
                "I don't see a scan result yet in this session. Head to 'Upload & Scan', analyze an MRI, "
                "and then ask me again — I'll be able to explain it."
            ),
            "intent": "explain_scan_result",
            "category": "Platform",
            "source": "System",
            "confidence": 1.0,
            "retrieved_facts": [],
            "suggested_questions": [],
        }

    # 4. Hybrid Knowledge Base Retrieval (offline only, no LLM or network calls)
    context_kw = extract_context_keywords_from_history(chat_history)
    retrieval_query = _rewrite_followup_query(message, chat_history)
    retriever = get_retriever()
    msg_kw = extract_keywords(message)
    is_topic_change = (len(msg_kw) >= 2) and not any(
        t.strip("?!.,") in {"it", "its", "this", "that", "they", "them", "those", "these"}
        for t in message.lower().split()
    ) and not (len(message.split()) <= 4 and any(t.strip("?!.,") in _FOLLOWUP_SUBINTENTS for t in message.lower().split()))
    retrieved_facts = retriever.retrieve(
        retrieval_query,
        top_k=6,
        context_keywords=None if is_topic_change else context_kw,
    )
    for fact in retrieved_facts:
        if fact.get("source") in {"NCI", "NINDS", "NCI, NINDS"}:
            fact["source"] = "NeuroScan Educational KB"

    # If user's intent changed (e.g. "what about treatment?"), avoid repeating the exact last KB entry
    last_id = _last_assistant_fact_id(chat_history)
    best_fact = None
    if retrieved_facts:
        sub_kw = msg_kw & _FOLLOWUP_SUBINTENTS
        if sub_kw:
            for cand in retrieved_facts:
                cand_text = (cand.get("question", "") + " " + cand.get("intent", "") + " " + cand.get("answer", "")).lower()
                if cand.get("id") != last_id and cand.get("score", 0) >= threshold and any(k in cand_text for k in sub_kw):
                    best_fact = cand
                    break
        if best_fact is None:
            for cand in retrieved_facts:
                if cand.get("id") != last_id or len(retrieved_facts) == 1:
                    best_fact = cand
                    break
        if best_fact is None:
            best_fact = retrieved_facts[0]

    top_score = float(best_fact["score"]) if best_fact else 0.0

    if best_fact and top_score >= threshold:
        answer_text = _apply_safety_filter(best_fact["answer"], append_closing=True)
        return {
            "answer": answer_text,
            "intent": best_fact["intent"],
            "category": best_fact["category"],
            "source": best_fact["source"],
            "confidence": round(top_score, 4),
            "retrieved_facts": [best_fact] + [f for f in retrieved_facts if f.get("id") != best_fact.get("id")][:3],
            "suggested_questions": [],
        }

    # Low Confidence / Out-of-Scope Honest Fallback
    fallback_text = (
        "I don't have reliable information on that in the app's educational knowledge base. "
        "I can help with brain tumor basics, MRI concepts, symptoms, and how to use NeuroScan AI. "
        "A doctor is the right person to ask for personal medical advice."
    )
    return {
        "answer": fallback_text,
        "intent": "fallback",
        "category": "Fallback",
        "source": "System",
        "confidence": round(top_score, 4),
        "retrieved_facts": retrieved_facts,
        "suggested_questions": [
            "What are common brain tumor symptoms?",
            "What treatments are available for brain tumors?",
            "Why is MRI used for brain tumors?",
        ],
    }


def get_response(
    message: str,
    chat_history: list[dict[str, str]] | None = None,
    scan_result: dict[str, Any] | None = None,
    threshold: float = DEFAULT_RETRIEVAL_THRESHOLD,
) -> str:
    """Return Mastishka's formatted text response for a user message."""
    res = get_response_dict(message, chat_history=chat_history, scan_result=scan_result, threshold=threshold)
    answer = res["answer"]
    category = res.get("category")
    source = res.get("source")

    # Append medical disclaimer if sensitive category
    if category in DISCLAIMER_CATEGORIES and MEDICAL_DISCLAIMER not in answer:
        answer = f"{answer}\n\n{MEDICAL_DISCLAIMER}"

    # Append Source caption if response comes from local KB
    if source == "NeuroScan Educational KB" and "Source" not in answer:
        answer = f"{answer}\n\n*Source: {source}*"

    # Append suggested questions if fallback
    suggested = res.get("suggested_questions")
    if res.get("intent") == "fallback" and suggested:
        suggestions_str = "\n".join([f"• {q}" for q in suggested])
        answer = f"{answer}\n\n**Suggested Questions:**\n{suggestions_str}"

    return answer
