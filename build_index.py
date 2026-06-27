"""Скрипт первичной индексации базы знаний."""

from services.rag_service import get_rag_service


def main():
    print("Построение векторного индекса...")
    rag = get_rag_service()
    rag.build_index(force_rebuild=True)
    docs = rag.search("дедлайн практических работ", k=2)
    print(f"Индекс готов. Тестовый поиск вернул {len(docs)} чанков.")
    for i, doc in enumerate(docs, 1):
        print(f"\n--- Чанк {i} (module={doc.metadata.get('module')}) ---")
        print(doc.page_content[:200], "...")


if __name__ == "__main__":
    main()
