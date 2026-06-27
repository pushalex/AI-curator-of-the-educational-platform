"""Streamlit-фронтенд ИИ-куратора с чатом и аналитическим дашбордом."""

import httpx
import plotly.express as px
import streamlit as st

from services.agent_service import get_curator_agent
from services.logger_service import get_requests_by_day, get_top_topics, get_total_requests

API_BASE_URL = "http://127.0.0.1:8000"
USE_API = False


def render_analytics_sidebar():
    """Боковая панель с дашбордом аналитики."""
    st.sidebar.header("📊 Аналитика")

    total = get_total_requests()
    st.sidebar.metric("Всего запросов", total)

    top_topics = get_top_topics()
    if not top_topics.empty:
        fig_topics = px.bar(
            top_topics,
            x="count",
            y="topic",
            orientation="h",
            title="Топ тем",
            labels={"count": "Запросов", "topic": "Тема"},
        )
        fig_topics.update_layout(height=300, margin=dict(l=0, r=0, t=40, b=0))
        st.sidebar.plotly_chart(fig_topics, use_container_width=True)
    else:
        st.sidebar.info("Пока нет данных для аналитики.")

    daily = get_requests_by_day()
    if not daily.empty:
        fig_daily = px.line(
            daily,
            x="date",
            y="count",
            title="Запросы по дням",
            labels={"date": "Дата", "count": "Запросов"},
            markers=True,
        )
        fig_daily.update_layout(height=250, margin=dict(l=0, r=0, t=40, b=0))
        st.sidebar.plotly_chart(fig_daily, use_container_width=True)


def get_answer_via_api(user_id: str, question: str, user_level: str) -> dict:
    """Запрос к FastAPI-бэкенду."""
    with httpx.Client(timeout=60.0) as client:
        response = client.post(
            f"{API_BASE_URL}/chat",
            json={
                "user_id": user_id,
                "question": question,
                "user_level": user_level,
            },
        )
        response.raise_for_status()
        return response.json()


def get_answer_direct(user_id: str, question: str, user_level: str) -> dict:
    """Прямой вызов агента (без FastAPI)."""
    return get_curator_agent().answer(
        question=question,
        user_id=user_id,
        user_level=user_level,
    )


def main():
    st.set_page_config(
        page_title="ИИ-куратор",
        page_icon="🎓",
        layout="wide",
    )

    st.title("🎓 ИИ-куратор образовательной платформы")
    st.caption("Курс: «Разработка ИИ-агентов и RAG-систем»")

    render_analytics_sidebar()

    with st.sidebar:
        st.divider()
        st.subheader("⚙️ Настройки")
        user_id = st.text_input("ID студента", value="student_123")
        user_level = st.radio(
            "Уровень",
            options=["beginner", "advanced"],
            format_func=lambda x: "Начинающий" if x == "beginner" else "Продвинутый",
        )
        use_api = st.checkbox("Использовать FastAPI-бэкенд", value=USE_API)

        if st.button("Очистить историю чата"):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("topic"):
                st.caption(f"Тема: {message['topic']}")

    if prompt := st.chat_input("Задайте вопрос куратору..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Куратор думает..."):
                try:
                    if use_api:
                        result = get_answer_via_api(user_id, prompt, user_level)
                    else:
                        result = get_answer_direct(user_id, prompt, user_level)

                    answer = result["response"]
                    topic = result.get("detected_topic", "")
                except Exception as exc:
                    answer = f"Ошибка: {exc}"
                    topic = "ошибка"

            st.markdown(answer)
            if topic:
                st.caption(f"Тема: {topic}")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "topic": topic}
        )

    with st.expander("💡 Примеры вопросов"):
        st.markdown(
            """
            - Каковы правила сдачи практических работ?
            - Что делать при ошибке ModuleNotFoundError?
            - Какие темы в модуле 2?
            - Когда мой ближайший дедлайн?
            - Чем LCEL отличается от LLMChain?
            """
        )


if __name__ == "__main__":
    main()
