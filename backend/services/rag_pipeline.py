"""LangChain-based Retrieval-Augmented Generation pipeline with grounded citations."""

import logging
import re
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from backend.config import get_settings
from backend.schemas import SourceCitation
from backend.services.embeddings import get_embedding_provider
from backend.services.vector_store import RetrievedChunk, get_vector_store

logger = logging.getLogger(__name__)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I couldn't find sufficient information to answer this question in your uploaded documents."
)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in",
    "into", "is", "it", "its", "many", "may", "me", "more", "most", "much", "my", "no",
    "not", "of", "on", "or", "our", "out", "regarding", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "to", "two", "under", "up", "us", "was", "we", "were", "what", "when",
    "where", "which", "who", "whom", "why", "will", "with", "would", "you", "your",
    "explain", "tell", "compare", "mentioned", "stated", "document", "documents",
    "uploaded", "company", "policy", "policies",
}

_FOLLOWUP_MARKERS = {
    "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "he", "she", "his", "her", "who", "whom", "whose", "which", "more",
    "else", "also", "above", "previous", "final", "detail", "details",
}


class RAGGenerationError(Exception):
    """Raised when the configured LLM fails to generate an answer."""


@dataclass(frozen=True)
class RAGResult:
    """Structured output returned by the RAG pipeline."""

    answer: str
    sources: list[SourceCitation]
    insufficient_evidence: bool


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return {tok for tok in tokens if tok not in _STOPWORDS}


def _heuristic_contextualize_query(
    question: str,
    chat_history: list[tuple[str, str]],
) -> str:
    """Enrich short or follow-up questions with recent user context for better retrieval."""
    if not chat_history:
        return question

    q_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
    is_followup = len(question.split()) <= 12 or bool(q_tokens & _FOLLOWUP_MARKERS)
    if not is_followup:
        return question

    recent_user_turns = [content for role, content in chat_history if role == "user"][-2:]
    if not recent_user_turns:
        return question

    context_keywords = _tokenize_keywords(" ".join(recent_user_turns))
    if not context_keywords:
        return question

    # Keep the original question intact while appending prior topic keywords for retrieval
    return f"{question} ({' '.join(sorted(context_keywords)[:8])})"


def _build_langchain_llm() -> ChatOpenAI:
    settings = get_settings()
    return ChatOpenAI(
        model=settings.LLM_MODEL,
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
        temperature=settings.LLM_TEMPERATURE,
        timeout=settings.LLM_TIMEOUT_SECONDS,
        max_tokens=settings.LLM_MAX_TOKENS,
        max_retries=1,
    )


def _contextualize_query_with_llm(
    question: str,
    chat_history: list[tuple[str, str]],
) -> str:
    """Rewrite a follow-up question into a standalone search query using the LLM."""
    if not chat_history:
        return question

    llm = _build_langchain_llm()
    history_messages: list[BaseMessage] = []
    for role, content in chat_history[-4:]:
        if role == "user":
            history_messages.append(HumanMessage(content=content))
        else:
            history_messages.append(AIMessage(content=content))

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given the conversation history and the latest user question, rewrite the latest "
                "question into a concise standalone search query for retrieving relevant enterprise "
                "document passages. Do NOT answer the question. Return only the standalone query.",
            ),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )
    chain = prompt | llm
    try:
        response = chain.invoke({"history": history_messages, "question": question})
        rewritten = str(response.content).strip()
        return rewritten if rewritten else question
    except Exception as exc:  # noqa: BLE001
        logger.warning("Query contextualization fell back to heuristic: %s", type(exc).__name__)
        return _heuristic_contextualize_query(question, chat_history)


def _format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Source {idx} | File: {chunk.filename} | Page: {chunk.page_number}]\n"
            f"{chunk.chunk_text}"
        )
    return "\n\n---\n\n".join(blocks)


def _chunks_to_citations(chunks: list[RetrievedChunk]) -> list[SourceCitation]:
    citations: list[SourceCitation] = []
    seen_keys: set[tuple[int, int, str]] = set()
    for chunk in chunks:
        key = (chunk.document_id, chunk.page_number, chunk.chunk_id)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        excerpt = chunk.chunk_text.strip()
        if len(excerpt) > 450:
            excerpt = excerpt[:447].rstrip() + "..."
        citations.append(
            SourceCitation(
                document_id=chunk.document_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                excerpt=excerpt,
                score=chunk.score,
            )
        )
    return citations


def _is_refusal_response(text: str) -> bool:
    lowered = text.strip().lower()
    refusal_phrases = [
        "couldn't find sufficient information",
        "could not find sufficient information",
        "insufficient information to answer",
        "do not contain information",
        "does not contain information",
        "not mentioned in the provided",
        "not available in the uploaded documents",
    ]
    return any(phrase in lowered for phrase in refusal_phrases)


def _generate_with_llm(
    question: str,
    chunks: list[RetrievedChunk],
    chat_history: list[tuple[str, str]],
) -> RAGResult:
    llm = _build_langchain_llm()
    history_messages: list[BaseMessage] = []
    for role, content in chat_history[-6:]:
        if role == "user":
            history_messages.append(HumanMessage(content=content))
        else:
            history_messages.append(AIMessage(content=content))

    system_prompt = (
        "You are EnterpriseIQ, an accurate and verifiable enterprise knowledge assistant.\n"
        "Answer the user's question ONLY using the retrieved document excerpts below.\n\n"
        "Strict Rules:\n"
        "1. Ground every claim directly in the provided excerpts. Do not extrapolate or use outside knowledge.\n"
        "2. Include inline citations in the format [Filename, Page X] for factual statements.\n"
        "3. Never fabricate filenames, page numbers, or quotes.\n"
        "4. If the excerpts do not contain sufficient evidence to answer the question, respond ONLY with:\n"
        f'"{INSUFFICIENT_EVIDENCE_MESSAGE}"\n\n'
        "Retrieved Document Excerpts:\n"
        "{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )

    context_text = _format_context_blocks(chunks)
    chain = prompt | llm

    try:
        response = chain.invoke(
            {
                "context": context_text,
                "history": history_messages,
                "question": question,
            }
        )
    except Exception as exc:
        logger.error("LLM invocation failed: %s", type(exc).__name__)
        raise RAGGenerationError(
            f"Unable to generate response from the configured LLM provider ({type(exc).__name__})."
        ) from exc

    answer = str(response.content).strip()
    if not answer or _is_refusal_response(answer):
        return RAGResult(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            sources=[],
            insufficient_evidence=True,
        )

    return RAGResult(
        answer=answer,
        sources=_chunks_to_citations(chunks),
        insufficient_evidence=False,
    )


def _generate_extractive_answer(
    question: str,
    search_query: str,
    chunks: list[RetrievedChunk],
) -> RAGResult:
    """Grounded extractive synthesizer when LLM_PROVIDER=extractive or no API key is configured."""
    query_terms = _tokenize_keywords(question)
    expanded_terms = _tokenize_keywords(search_query)

    # Require meaningful term overlap between the question (or its contextualized form) and chunks
    best_direct_overlap = 0
    best_expanded_overlap = 0
    scored_sentences: list[tuple[float, RetrievedChunk, str]] = []

    for chunk in chunks:
        filename_tokens = set(re.findall(r"[a-z0-9]{2,}", chunk.filename.lower()))
        chunk_tokens = set(re.findall(r"[a-z0-9]{2,}", chunk.chunk_text.lower())) | filename_tokens
        direct_overlap = len(query_terms & chunk_tokens)
        expanded_overlap = len(expanded_terms & chunk_tokens)
        best_direct_overlap = max(best_direct_overlap, direct_overlap)
        best_expanded_overlap = max(best_expanded_overlap, expanded_overlap)

        # Join soft PDF line-wraps while preserving paragraph breaks before splitting sentences
        unwrapped_text = re.sub(r"(?<!\n)\n(?!\n)", " ", chunk.chunk_text)
        raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", unwrapped_text) if s.strip()]

        # Merge short heading sentences (<= 6 words) with following content sentences in the chunk
        sentences: list[str] = []
        idx = 0
        while idx < len(raw_sentences):
            current = raw_sentences[idx]
            if len(current.split()) <= 6 and idx + 1 < len(raw_sentences):
                merged_parts = [current]
                idx += 1
                while idx < len(raw_sentences) and len(" ".join(merged_parts).split()) < 35:
                    merged_parts.append(raw_sentences[idx])
                    idx += 1
                sentences.append(" ".join(merged_parts))
            else:
                sentences.append(current)
                idx += 1

        query_prefixes = {t[:5] for t in query_terms if len(t) >= 5}
        for sent in sentences:
            sent_tokens = set(re.findall(r"[a-z0-9]{2,}", sent.lower()))
            sent_prefixes = {t[:5] for t in sent_tokens if len(t) >= 5}
            q_hits = len(query_terms & sent_tokens) + (0.5 * len(query_prefixes & sent_prefixes))
            exp_hits = len(expanded_terms & sent_tokens)
            if q_hits > 0 or exp_hits > 0:
                score = (q_hits * 2.0) + (exp_hits * 0.8) + chunk.score
                scored_sentences.append((score, chunk, sent))

    is_followup_expanded = len(expanded_terms) > len(query_terms)
    min_required_direct = min(2, len(query_terms)) if len(query_terms) >= 3 else min(1, len(query_terms))
    insufficient_lexical_match = (
        best_direct_overlap < min_required_direct and not is_followup_expanded
    ) or (is_followup_expanded and best_expanded_overlap < 2)

    if not scored_sentences or insufficient_lexical_match:
        return RAGResult(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            sources=[],
            insufficient_evidence=True,
        )

    # Sort sentences by relevance while ensuring diversity across distinct documents/pages
    scored_sentences.sort(key=lambda item: item[0], reverse=True)

    selected: list[tuple[RetrievedChunk, str]] = []
    seen_texts: set[str] = set()
    used_docs: set[int] = set()

    # First pass: take top sentence per distinct document so multi-doc comparisons cover all docs
    for _score, chunk, sent in scored_sentences:
        if chunk.document_id not in used_docs and sent not in seen_texts:
            selected.append((chunk, sent))
            seen_texts.add(sent)
            used_docs.add(chunk.document_id)
        if len(selected) >= 4:
            break

    # Second pass: fill up to 4 top sentences overall
    for _score, chunk, sent in scored_sentences:
        if len(selected) >= 4:
            break
        if sent not in seen_texts:
            selected.append((chunk, sent))
            seen_texts.add(sent)

    if not selected:
        return RAGResult(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            sources=[],
            insufficient_evidence=True,
        )

    lines = ["Based on the uploaded documents:"]
    supporting_chunks: list[RetrievedChunk] = []
    for chunk, sent in selected:
        lines.append(f"- {sent} [{chunk.filename}, Page {chunk.page_number}]")
        supporting_chunks.append(chunk)

    return RAGResult(
        answer="\n".join(lines),
        sources=_chunks_to_citations(supporting_chunks),
        insufficient_evidence=False,
    )


def answer_question(
    question: str,
    user_id: int,
    chat_history: list[tuple[str, str]] | None = None,
    document_ids: list[int] | None = None,
) -> RAGResult:
    """Execute the full RAG retrieval + grounded answer generation pipeline."""
    settings = get_settings()
    history = chat_history or []

    use_openai_llm = (
        settings.LLM_PROVIDER == "openai_compatible"
        and bool(settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.strip())
    )

    if use_openai_llm and history:
        search_query = _contextualize_query_with_llm(question, history)
    else:
        search_query = _heuristic_contextualize_query(question, history)

    embedding_provider = get_embedding_provider()
    query_embedding = embedding_provider.embed_query(search_query)

    vector_store = get_vector_store()
    raw_chunks = vector_store.query_chunks(
        query_embedding=query_embedding,
        user_id=user_id,
        top_k=settings.RETRIEVAL_TOP_K,
        document_ids=document_ids,
    )

    relevant_chunks = [
        chunk for chunk in raw_chunks if chunk.score >= settings.RELEVANCE_SCORE_THRESHOLD
    ]

    query_terms = _tokenize_keywords(search_query)
    retrieved_terms = {
        term
        for chunk in relevant_chunks
        for term in _tokenize_keywords(chunk.chunk_text)
    }
    missing_terms = sorted(query_terms - retrieved_terms)
    if missing_terms:
        keyword_chunks = vector_store.query_keyword_chunks(
            keywords=missing_terms,
            user_id=user_id,
            top_k=settings.RETRIEVAL_TOP_K,
            document_ids=document_ids,
        )
        chunks_by_id = {chunk.chunk_id: chunk for chunk in relevant_chunks}
        for chunk in keyword_chunks:
            chunks_by_id.setdefault(chunk.chunk_id, chunk)
        relevant_chunks = list(chunks_by_id.values())

    if not relevant_chunks:
        return RAGResult(
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            sources=[],
            insufficient_evidence=True,
        )

    if use_openai_llm:
        return _generate_with_llm(question=question, chunks=relevant_chunks, chat_history=history)

    return _generate_extractive_answer(
        question=question,
        search_query=search_query,
        chunks=relevant_chunks,
    )
