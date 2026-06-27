"""RAG-сервис: индексация документов и семантический поиск через Chroma."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


class RAGService:
    """Загрузка методичек, чанкинг, эмбеддинги и поиск с фильтрацией по метаданным."""

    COLLECTION_NAME = "edu_knowledge_base"

    def __init__(self) -> None:
        self._embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_API_BASE,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._vectorstore: Chroma | None = None

    def _parse_faq_sections(self, text: str, base_meta: dict[str, str]) -> list[Document]:
        """Разбивает FAQ на Q&A-блоки с уточнёнными метаданными."""
        documents: list[Document] = []
        sections = re.split(r"---+", text)

        for section in sections:
            section = section.strip()
            if not section:
                continue

            topic_match = re.search(r"РАЗДЕЛ:\s*(.+)", section)
            section_topic = topic_match.group(1).strip() if topic_match else base_meta["topic"]

            qa_blocks = re.split(r"(?=Вопрос:)", section)
            for block in qa_blocks:
                block = block.strip()
                if not block.startswith("Вопрос:"):
                    continue
                documents.append(
                    Document(
                        page_content=block,
                        metadata={
                            **base_meta,
                            "topic": section_topic,
                        },
                    )
                )
        return documents

    def _parse_syllabus_modules(self, text: str, base_meta: dict[str, str]) -> list[Document]:
        """Разбивает программу курса по модулям."""
        documents: list[Document] = []
        module_blocks = re.split(r"(?=МОДУЛЬ \d+:)", text)

        for block in module_blocks:
            block = block.strip()
            if not block.startswith("МОДУЛЬ"):
                if block:
                    documents.append(Document(page_content=block, metadata=base_meta))
                continue

            module_match = re.match(r"МОДУЛЬ (\d+):", block)
            module_num = module_match.group(1) if module_match else "unknown"
            documents.append(
                Document(
                    page_content=block,
                    metadata={
                        **base_meta,
                        "module": f"module_{module_num}",
                        "topic": f"module_{module_num}",
                    },
                )
            )
        return documents

    def _load_raw_documents(self) -> list[Document]:
        """Загружает текстовые файлы и обогащает их метаданными."""
        all_docs: list[Document] = []

        for source in config.DOCUMENT_SOURCES:
            path: Path = source["path"]
            if not path.exists():
                continue

            text = path.read_text(encoding="utf-8")
            base_meta = {
                "module": source["module"],
                "topic": source["topic"],
                "resource_type": source["resource_type"],
                "source": path.name,
            }

            if source["resource_type"] == "faq":
                all_docs.extend(self._parse_faq_sections(text, base_meta))
            elif source["resource_type"] == "syllabus":
                all_docs.extend(self._parse_syllabus_modules(text, base_meta))
            else:
                all_docs.append(Document(page_content=text, metadata=base_meta))

        return all_docs

    def build_index(self, force_rebuild: bool = False) -> Chroma:
        """Строит или загружает векторную базу Chroma."""
        config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        if not force_rebuild and any(config.CHROMA_DIR.iterdir()):
            self._vectorstore = Chroma(
                collection_name=self.COLLECTION_NAME,
                embedding_function=self._embeddings,
                persist_directory=str(config.CHROMA_DIR),
            )
            return self._vectorstore

        raw_docs = self._load_raw_documents()
        chunks = self._splitter.split_documents(raw_docs)

        self._vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self._embeddings,
            collection_name=self.COLLECTION_NAME,
            persist_directory=str(config.CHROMA_DIR),
        )
        return self._vectorstore

    @property
    def vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            self.build_index()
        assert self._vectorstore is not None
        return self._vectorstore

    def search(
        self,
        query: str,
        k: int = 4,
        module: str | None = None,
        topic: str | None = None,
        resource_type: str | None = None,
    ) -> list[Document]:
        """Семантический поиск с опциональной фильтрацией по метаданным."""
        filters: dict[str, Any] = {}
        if module:
            filters["module"] = module
        if topic:
            filters["topic"] = topic
        if resource_type:
            filters["resource_type"] = resource_type

        search_kwargs: dict[str, Any] = {"k": k}
        if filters:
            search_kwargs["filter"] = filters

        return self.vectorstore.similarity_search(query, **search_kwargs)

    def get_context(self, query: str, **filter_kwargs: Any) -> str:
        """Возвращает объединённый контекст из найденных чанков."""
        docs = self.search(query, **filter_kwargs)
        if not docs:
            return ""
        return "\n\n---\n\n".join(doc.page_content for doc in docs)


_rag_instance: RAGService | None = None


def get_rag_service() -> RAGService:
    """Singleton-доступ к RAG-сервису."""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGService()
        _rag_instance.build_index()
    return _rag_instance
