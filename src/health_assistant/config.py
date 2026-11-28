"""Application configuration, safety rules, and constants."""
from __future__ import annotations

import os
from dotenv import load_dotenv

load_dotenv()

HF_MODEL_ID: str = os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
HF_TOKEN: str | None = os.getenv("HF_TOKEN") or None
MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "384"))
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.2"))

MEDLINEPLUS_API_URL: str = "https://wsearch.nlm.nih.gov/ws/query"
MEDLINEPLUS_MAX_RESULTS: int = int(os.getenv("MEDLINEPLUS_MAX_RESULTS", "3"))
MEDLINEPLUS_TIMEOUT_S: float = float(os.getenv("MEDLINEPLUS_TIMEOUT_S", "10"))

EMERGENCY_KEYWORDS: tuple[str, ...] = (
    "chest pain",
    "chest pressure",
    "shortness of breath",
    "difficulty breathing",
    "can't breathe",
    "cannot breathe",
    "trouble breathing",
    "slurred speech",
    "face drooping",
    "sudden numbness",
    "stroke",
    "seizure",
    "unconscious",
    "passed out",
    "severe bleeding",
    "coughing up blood",
    "vomiting blood",
    "anaphylaxis",
    "swelling of the throat",
    "throat closing",
    "suicidal",
    "kill myself",
    "overdose",
)

MEDICAL_DISCLAIMER: str = (
    "Disclaimer: This chatbot provides general health information sourced from NIH MedlinePlus "
    "for educational purposes only. It is not a medical diagnosis or a substitute for professional "
    "medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider."
)
