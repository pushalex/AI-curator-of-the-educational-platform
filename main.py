"""FastAPI-бэкенд ИИ-куратора."""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from services.agent_service import get_curator_agent
from services.lms_mock import get_student_schedule
from services.logger_service import get_requests_by_day, get_top_topics, get_total_requests
from services.rag_service import get_rag_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализация RAG-индекса при старте сервера."""
    get_rag_service().build_index()
    yield


app = FastAPI(
    title="ИИ-куратор образовательной платформы",
    description="RAG-ассистент с интеграцией LMS и аналитикой",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    user_id: str = Field(default="student_123", description="ID студента")
    question: str = Field(..., min_length=1, description="Вопрос студента")
    user_level: Literal["beginner", "advanced"] = Field(
        default="beginner", description="Уровень студента"
    )


class ChatResponse(BaseModel):
    response: str
    detected_topic: str


class AnalyticsResponse(BaseModel):
    total_requests: int
    top_topics: list[dict[str, int | str]]
    requests_by_day: list[dict[str, str | int]]


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        result = get_curator_agent().answer(
            question=request.question,
            user_id=request.user_id,
            user_level=request.user_level,
        )
        return ChatResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/lms/schedule/{student_id}")
def lms_schedule(student_id: str):
    schedule = get_student_schedule(student_id)
    if schedule is None:
        raise HTTPException(status_code=404, detail="Студент не найден")
    return schedule


@app.get("/analytics", response_model=AnalyticsResponse)
def analytics():
    top = get_top_topics()
    daily = get_requests_by_day()
    return AnalyticsResponse(
        total_requests=get_total_requests(),
        top_topics=top.to_dict(orient="records"),
        requests_by_day=[
            {"date": str(row["date"]), "count": int(row["count"])}
            for _, row in daily.iterrows()
        ],
    )


@app.post("/admin/rebuild-index")
def rebuild_index():
    get_rag_service().build_index(force_rebuild=True)
    return {"status": "index rebuilt"}
