"""Логирование запросов и аналитика для дашборда."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config


def _ensure_logs_dir() -> None:
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)


def log_interaction(
    user_id: str,
    user_query: str,
    detected_topic: str,
    ai_response: str,
) -> dict[str, Any]:
    """Записывает одно взаимодействие в JSONL-файл."""
    _ensure_logs_dir()

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "user_query": user_query,
        "detected_topic": detected_topic,
        "ai_response": ai_response,
    }

    with open(config.LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return entry


def load_logs() -> pd.DataFrame:
    """Загружает все логи в DataFrame. Возвращает пустой DF, если файла нет."""
    if not config.LOG_FILE.exists():
        return pd.DataFrame(
            columns=["timestamp", "user_id", "user_query", "detected_topic", "ai_response"]
        )

    records = []
    with open(config.LOG_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return pd.DataFrame(
            columns=["timestamp", "user_id", "user_query", "detected_topic", "ai_response"]
        )

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def get_top_topics(limit: int = 10) -> pd.DataFrame:
    """Топ наиболее частых тем из логов."""
    df = load_logs()
    if df.empty:
        return pd.DataFrame(columns=["topic", "count"])

    counts = df["detected_topic"].value_counts().head(limit).reset_index()
    counts.columns = ["topic", "count"]
    return counts


def get_requests_by_day() -> pd.DataFrame:
    """Количество запросов по дням."""
    df = load_logs()
    if df.empty:
        return pd.DataFrame(columns=["date", "count"])

    daily = (
        df.assign(date=df["timestamp"].dt.date)
        .groupby("date")
        .size()
        .reset_index(name="count")
    )
    return daily


def get_total_requests() -> int:
    """Общее число записанных запросов."""
    return len(load_logs())
