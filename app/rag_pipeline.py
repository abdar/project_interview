import os
import re
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from retriever import HybridRetriever

load_dotenv()


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        model_name: str = "openai/gpt-4o-mini",
        temperature: float = 0.2,
        min_score: float = 0.12,
    ) -> None:
        self.retriever = retriever
        self.model_name = model_name
        self.temperature = temperature
        self.min_score = min_score

        headers = {}
        site_url = os.getenv("OPENROUTER_SITE_URL")
        app_name = os.getenv("OPENROUTER_APP_NAME")
        if site_url:
            headers["HTTP-Referer"] = site_url
        if app_name:
            headers["X-Title"] = app_name

        self.client = OpenAI(
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=os.getenv("OPENROUTER_API_KEY"),
            default_headers=headers or None,
        )

    def answer_question(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.6,
    ) -> Dict:
        context, sources = self.retrieve_context(query, top_k=top_k, alpha=alpha)

        if not sources:
            return {
                "question": query,
                "answer": "I do not have enough information in the provided documents.",
                "sources": [],
                "context_length": 0,
            }

        system_prompt = (
            "You are a helpful assistant for Thai securities market information. "
            "Use only the provided context. If the context is insufficient, reply: "
            "'I do not have enough information in the provided documents.'. "
            "Answer in a natural, human conversational tone. "
            "Keep responses concise and factual, with short readable paragraphs. "
            "Use Markdown only when it improves readability. "
            "Do not force bullet points unless they clearly help. "
            "Do not include source citations or filenames in square brackets."
        )
        user_prompt = (
            "Context:\n"
            f"{context}\n\n"
            "Question: "
            f"{query}\n"
            "Answer:"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
            )
            answer = response.choices[0].message.content.strip()
            answer = re.sub(r"\[[^\]]+\.(?:md|txt)\]", "", answer, flags=re.IGNORECASE)
            answer = self._clean_answer(answer)
        except Exception as exc:
            answer = f"Error generating answer: {exc}"

        return {
            "question": query,
            "answer": answer,
            "sources": sources,
            "context_length": len(context),
        }

    def retrieve_context(self, query: str, top_k: int, alpha: float) -> Tuple[str, List[Dict]]:
        results = self.retriever.hybrid_search(query, top_k=top_k, alpha=alpha)

        context_parts: List[str] = []
        sources: List[Dict] = []
        for chunk, score in results:
            if score < self.min_score:
                continue
            context_parts.append(
                "\n".join(
                    [
                        f"[Source: {chunk['filename']} | Category: {chunk['category']} | Score: {score:.2f}]",
                        chunk["content"],
                    ]
                )
            )
            sources.append(
                {
                    "filename": chunk["filename"],
                    "category": chunk["category"],
                    "source_path": chunk.get("source_path", ""),
                    "relevance_score": float(score),
                }
            )

        context = "\n\n---\n\n".join(context_parts)
        return context, sources

    @staticmethod
    def _clean_answer(text: str) -> str:
        lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
        cleaned = "\n".join(lines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

