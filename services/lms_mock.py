"""Имитация LMS API: расписание и дедлайны студентов."""

from __future__ import annotations

import json
from typing import Any

import config


def get_student_schedule(student_id: str) -> dict[str, Any] | None:
    """
    Возвращает расписание и дедлайны студента по ID.

    Args:
        student_id: Идентификатор студента (например, 'student_123').

    Returns:
        Словарь с полями name, current_module, overdue_assignments, next_deadline
        или None, если студент не найден.
    """
    if not config.LMS_SCHEDULE_PATH.exists():
        return None

    data = json.loads(config.LMS_SCHEDULE_PATH.read_text(encoding="utf-8"))
    return data.get(student_id)


def format_schedule_for_prompt(student_id: str) -> str:
    """Форматирует данные LMS для включения в промпт агента."""
    schedule = get_student_schedule(student_id)
    if schedule is None:
        return ""

    lines = [
        f"Студент: {schedule.get('name', 'Неизвестно')}",
        f"Текущий модуль: {schedule.get('current_module', '—')}",
        f"Ближайший дедлайн: {schedule.get('next_deadline', '—')}",
    ]

    overdue = schedule.get("overdue_assignments", [])
    if overdue:
        lines.append(f"Просроченные задания: {', '.join(overdue)}")
    else:
        lines.append("Просроченных заданий нет.")

    return "\n".join(lines)


def is_deadline_question(query: str) -> bool:
    """Эвристика: вопрос касается дедлайнов или расписания."""
    keywords = (
        "дедлайн",
        "срок",
        "когда сдавать",
        "когда сдать",
        "расписан",
        "просроч",
        "задани",
        "практик",
    )
    query_lower = query.lower()
    return any(kw in query_lower for kw in keywords)
