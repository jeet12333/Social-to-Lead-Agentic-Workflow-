from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_core.documents import Document


class LocalKnowledgeBase:
    """Simple local retriever over a JSON knowledge base."""

    def __init__(self, kb_path: Path) -> None:
        self.kb_path = kb_path
        self.documents = self._load_documents()

    def _load_documents(self) -> list[Document]:
        payload = json.loads(self.kb_path.read_text(encoding="utf-8"))
        documents: list[Document] = []
        for item in payload["documents"]:
            documents.append(
                Document(
                    page_content=item["content"],
                    metadata={
                        "id": item["id"],
                        "title": item["title"],
                        "category": item["category"],
                        "keywords": item.get("keywords", []),
                    },
                )
            )
        return documents

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        query_terms = set(self._tokenize(query))
        scored_documents: list[tuple[int, Document]] = []

        for document in self.documents:
            search_text = " ".join(
                [
                    document.metadata.get("title", ""),
                    document.page_content,
                    " ".join(document.metadata.get("keywords", [])),
                ]
            )
            document_terms = set(self._tokenize(search_text))
            overlap = len(query_terms & document_terms)

            keyword_bonus = 0
            for keyword in document.metadata.get("keywords", []):
                keyword_bonus += 2 if keyword.lower() in query.lower() else 0

            score = overlap + keyword_bonus
            if score > 0:
                scored_documents.append((score, document))

        scored_documents.sort(
            key=lambda item: (
                item[0],
                item[1].metadata.get("category", ""),
                item[1].metadata.get("title", ""),
            ),
            reverse=True,
        )

        if scored_documents:
            return [document for _, document in scored_documents[:top_k]]

        return self.documents[:top_k]

    def format_context(self, documents: list[Document]) -> str:
        return "\n".join(
            f"- {document.metadata['title']}: {document.page_content}" for document in documents
        )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

