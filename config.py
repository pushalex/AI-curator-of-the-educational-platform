"""Конфигурация приложения ИИ-куратора."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MOCK_DATA_DIR = BASE_DIR / "mock_data"
CHROMA_DIR = BASE_DIR / "chroma_db"
LOGS_DIR = BASE_DIR / "logs"
LOG_FILE = LOGS_DIR / "interactions.jsonl"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE") or None
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

DOCUMENT_SOURCES = [
    {
        "path": MOCK_DATA_DIR / "faq.txt",
        "module": "general",
        "topic": "faq",
        "resource_type": "faq",
    },
    {
        "path": MOCK_DATA_DIR / "syllabus.txt",
        "module": "course",
        "topic": "syllabus",
        "resource_type": "syllabus",
    },
]

LMS_SCHEDULE_PATH = MOCK_DATA_DIR / "lms_schedule.json"
