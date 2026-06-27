"""Сервис ИИ-куратора: промпты, few-shot примеры и генерация ответов."""

from __future__ import annotations

import re
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_openai import ChatOpenAI

import config
from services.lms_mock import format_schedule_for_prompt, is_deadline_question
from services.logger_service import log_interaction
from services.rag_service import get_rag_service

UserLevel = Literal["beginner", "advanced"]

FORBIDDEN_PATTERNS = (
    r"измен(ить|и)\s+оценк",
    r"постав(ь|ить)\s+\d",
    r"перенес(и|ти)\s+дедлайн",
    r"продл(и|ить)\s+срок",
    r"измен(ить|и)\s+расписан",
)

FEW_SHOT_EXAMPLES = [
    {
        "input": "Как сдать практическую работу вовремя?",
        "context": (
            "Все практические задания должны быть отправлены до 25-го числа "
            "текущего месяца (до 23:59 МСК)."
        ),
        "user_level": "beginner",
        "output": (
            "Практические работы нужно сдать до 25-го числа текущего месяца, "
            "до 23:59 по московскому времени. Рекомендую загрузить файл заранее — "
            "за день-два до дедлайна, чтобы избежать технических сбоев."
        ),
    },
    {
        "input": "Чем LCEL отличается от LLMChain?",
        "context": (
            "LLMChain — legacy-подход. LCEL использует оператор пайпа (|), "
            "поддерживает streaming, параллельное выполнение и async."
        ),
        "user_level": "advanced",
        "output": (
            "LLMChain — монолитный legacy-класс с жёстко зашитой логикой. "
            "LCEL (LangChain Expression Language) — декларативный пайплайн через "
            "оператор `|`: нативный streaming, RunnableParallel, встроенный async "
            "и композиция цепочек без наследования."
        ),
    },
    {
        "input": "Поставь мне 100 баллов за практику 1.1",
        "context": "(нет данных — запрос вне компетенции куратора)",
        "user_level": "beginner",
        "output": (
            "Я не могу выставлять или изменять оценки — это делает только "
            "сертифицированный проверяющий эксперт. Могу подсказать критерии "
            "оценивания по вашей работе, если спросите."
        ),
    },
]

LEVEL_INSTRUCTIONS = {
    "beginner": (
        "Студент — начинающий. Объясняй простым языком, без лишнего жаргона. "
        "Используй аналогии и пошаговые инструкции."
    ),
    "advanced": (
        "Студент — продвинутый. Давай глубокие технические объяснения, "
        "упоминай архитектурные детали и нюансы реализации."
    ),
}

SYSTEM_TEMPLATE = """Ты — ИИ-куратор образовательной платформы по курсу «Разработка ИИ-агентов и RAG-систем».

Тон: поддерживающий, наставнический. Без маркетингового жаргона. Строго на основе фактов из базы знаний.

ОГРАНИЧЕНИЯ (обязательны):
- Ты НЕ МОЖЕШЬ менять расписание, переносить дедлайны или выставлять/изменять оценки.
- Если в контексте нет информации для ответа — отвечай ТОЧНО: «Я не владею этой информацией».
- Не выдумывай факты. Не ссылайся на ресурсы, которых нет в контексте.

{level_instruction}

Контекст из базы знаний:
{context}

Данные LMS (расписание студента):
{lms_data}
"""

CURATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_TEMPLATE),
        FewShotChatMessagePromptTemplate(
            example_prompt=ChatPromptTemplate.from_messages(
                [
                    ("human", "Вопрос ({user_level}): {input}\nКонтекст: {context}"),
                    ("ai", "{output}"),
                ]
            ),
            examples=FEW_SHOT_EXAMPLES,
        ),
        ("human", "Вопрос ({user_level}): {question}"),
    ]
)


def detect_topic(query: str) -> str:
    """Простая классификация темы для аналитики."""
    query_lower = query.lower()

    topic_rules = [
        ("дедлайны", ("дедлайн", "срок", "сдать", "просроч")),
        ("оценки", ("оценк", "балл", "проверк")),
        ("организация", ("налог", "документ", "поддержк", "продлен")),
        ("учебные_вопросы", ("ошибк", "код", "установ", "модул", "библиотек")),
        ("rag_и_векторы", ("chroma", "faiss", "эмбеддинг", "вектор", "rag", "чанк")),
        ("langchain", ("langchain", "lcel", "llmchain", "chain")),
        ("программа_курса", ("модуль", "программ", "курс", "тема")),
    ]

    for topic, keywords in topic_rules:
        if any(kw in query_lower for kw in keywords):
            return topic
    return "прочее"


def is_forbidden_request(query: str) -> bool:
    """Проверяет, просит ли студент действие вне полномочий куратора."""
    query_lower = query.lower()
    return any(re.search(pattern, query_lower) for pattern in FORBIDDEN_PATTERNS)


class CuratorAgent:
    """ИИ-куратор с RAG, адаптацией по уровню и интеграцией LMS."""

    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            model=config.OPENAI_MODEL,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_API_BASE,
            temperature=0.3,
        )
        self._chain = CURATOR_PROMPT | self._llm | StrOutputParser()
        self._rag = get_rag_service()

    def answer(
        self,
        question: str,
        user_id: str = "anonymous",
        user_level: UserLevel = "beginner",
    ) -> dict[str, str]:
        """Генерирует ответ куратора и логирует взаимодействие."""
        topic = detect_topic(question)

        if is_forbidden_request(question):
            response = (
                "Я не могу выполнить это действие. Куратор не имеет права менять "
                "расписание, переносить дедлайны или выставлять оценки. "
                "Обратитесь в службу поддержки платформы при необходимости."
            )
            log_interaction(user_id, question, topic, response)
            return {"response": response, "detected_topic": topic}

        context = self._rag.get_context(question)

        lms_data = ""
        if is_deadline_question(question):
            lms_data = format_schedule_for_prompt(user_id)
            if not lms_data:
                lms_data = "Данные студента в LMS не найдены."

        if not context and not lms_data:
            response = "Я не владею этой информацией."
            log_interaction(user_id, question, topic, response)
            return {"response": response, "detected_topic": topic}

        response = self._chain.invoke(
            {
                "question": question,
                "user_level": user_level,
                "context": context or "(контекст из базы знаний отсутствует)",
                "lms_data": lms_data or "(данные LMS не запрошены)",
                "level_instruction": LEVEL_INSTRUCTIONS[user_level],
            }
        )

        log_interaction(user_id, question, topic, response)
        return {"response": response, "detected_topic": topic}


_agent_instance: CuratorAgent | None = None


def get_curator_agent() -> CuratorAgent:
    """Singleton-доступ к агенту-куратору."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = CuratorAgent()
    return _agent_instance
