"""Chunked text embeddings and cosine similarity scoring."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_MAX_WORDS = 100
DEFAULT_OVERLAP_WORDS = 20
DEFAULT_MAX_TOKENS = 256
_MAX_RAW_TOKEN_CHARS = 200


@runtime_checkable
class Embedder(Protocol):
    """Protocol for text embedding backends."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading embedder backed by ``sentence-transformers``."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.environ.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        self._model: Any = None

    def _get_model(self) -> Any:
        """Lazily import ``sentence_transformers`` and load model weights."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def tokenizer(self) -> Any:
        """Return the underlying model tokenizer, loading the model if needed."""
        return self._get_model().tokenizer

    @property
    def max_seq_length(self) -> int:
        """Return the model's maximum sequence length in tokens."""
        return int(self._get_model().max_seq_length)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with normalized vectors, loading the model on first use."""
        if not texts:
            return []

        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in row] for row in vectors]


def _count_tokens(text: str, tokenizer: Any) -> int:
    """Return the token count for ``text`` including special tokens when supported."""
    if hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=True))
        except TypeError:
            return len(tokenizer.encode(text))
    return len(tokenizer(text)["input_ids"])


def _split_oversized_token(
    token: str,
    tokenizer: Any,
    max_tokens: int,
) -> list[str]:
    """Split a single whitespace-free token into slices fitting within ``max_tokens``."""
    pieces: list[str] = []
    start = 0
    total_chars = len(token)

    while start < total_chars:
        lo = 1
        hi = total_chars - start
        best = 0

        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = token[start : start + mid]
            if _count_tokens(candidate, tokenizer) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best == 0:
            raise ValueError(
                f"max_tokens={max_tokens} is too small to fit even a single character "
                "with tokenizer special tokens."
            )

        pieces.append(token[start : start + best])
        start += best

    return pieces


def _split_text_to_token_limit(
    text: str,
    tokenizer: Any,
    max_tokens: int,
    overlap_words: int = 0,
) -> list[str]:
    """Split ``text`` so every returned chunk has at most ``max_tokens`` tokens."""
    if _count_tokens(text, tokenizer) <= max_tokens:
        return [text]

    expanded_words: list[str] = []
    for word in text.split():
        if _count_tokens(word, tokenizer) <= max_tokens:
            expanded_words.append(word)
        else:
            expanded_words.extend(_split_oversized_token(word, tokenizer, max_tokens))

    if not expanded_words:
        return []

    chunks: list[str] = []
    start = 0
    total_words = len(expanded_words)

    while start < total_words:
        lo = 1
        hi = total_words - start
        best = 0

        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = " ".join(expanded_words[start : start + mid])
            if _count_tokens(candidate, tokenizer) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best == 0:
            raise ValueError(
                f"max_tokens={max_tokens} is too small to fit a single token "
                "with tokenizer special tokens."
            )

        end = start + best
        chunks.append(" ".join(expanded_words[start:end]))
        if end >= total_words:
            break

        effective_overlap = min(max(0, overlap_words), best - 1)
        start = end - effective_overlap

    for chunk in chunks:
        if _count_tokens(chunk, tokenizer) > max_tokens:
            raise ValueError(
                f"Chunk exceeds max_tokens={max_tokens} after token-limit splitting."
            )

    return chunks


def _split_long_raw_words(words: list[str], max_chars: int = _MAX_RAW_TOKEN_CHARS) -> list[str]:
    """Slice individual whitespace-free tokens longer than ``max_chars``."""
    expanded: list[str] = []
    for word in words:
        if len(word) <= max_chars:
            expanded.append(word)
        else:
            for start in range(0, len(word), max_chars):
                expanded.append(word[start : start + max_chars])
    return expanded


def chunk_text(
    text: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    *,
    tokenizer: Any | None = None,
    max_tokens: int | None = None,
) -> list[str]:
    """Split text into word-bounded (and optionally token-bounded) chunks.

    Consecutive non-empty lines are packed until adding the next line would
    exceed ``max_words``. Any single line longer than ``max_words`` is split
    into overlapping sliding word windows stepping by
    ``max_words - overlap_words``. When both ``tokenizer`` and ``max_tokens``
    are provided, every returned chunk is additionally split to strictly
    satisfy ``_count_tokens(chunk, tokenizer) <= max_tokens``.
    """
    if max_words <= 0:
        raise ValueError(f"max_words must be positive, got {max_words}")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError(
            f"overlap_words must satisfy 0 <= overlap_words < max_words "
            f"({max_words}), got {overlap_words}"
        )
    if max_tokens is not None and max_tokens < 4:
        raise ValueError(f"max_tokens must be >= 4, got {max_tokens}")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    draft_chunks: list[str] = []
    current_lines: list[str] = []
    current_word_count = 0
    step = max_words - overlap_words

    for line in lines:
        raw_words = line.split()
        if tokenizer is None and any(len(w) > _MAX_RAW_TOKEN_CHARS for w in raw_words):
            words = _split_long_raw_words(raw_words)
            effective_line = " ".join(words)
        else:
            words = raw_words
            effective_line = line
        line_word_count = len(words)

        if current_lines and current_word_count + line_word_count <= max_words:
            current_lines.append(effective_line)
            current_word_count += line_word_count
            continue

        if current_lines:
            draft_chunks.append("\n".join(current_lines))
            current_lines = []
            current_word_count = 0

        if line_word_count > max_words:
            start = 0
            while start < line_word_count:
                end = start + max_words
                draft_chunks.append(" ".join(words[start:end]))
                if end >= line_word_count:
                    break
                start += step
        else:
            current_lines = [effective_line]
            current_word_count = line_word_count

    if current_lines:
        draft_chunks.append("\n".join(current_lines))

    if tokenizer is not None and max_tokens is not None:
        token_chunks: list[str] = []
        for draft in draft_chunks:
            token_chunks.extend(
                _split_text_to_token_limit(
                    draft,
                    tokenizer,
                    max_tokens,
                    overlap_words=overlap_words,
                )
            )
        return token_chunks

    return draft_chunks


def chunk_for_embedder(
    text: str,
    embedder: Embedder,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[str]:
    """Chunk text using ``embedder``'s tokenizer and sequence limit when exposed."""
    if not text.strip():
        return []

    if isinstance(embedder, SentenceTransformerEmbedder) or (
        hasattr(embedder, "tokenizer") and hasattr(embedder, "max_seq_length")
    ):
        return chunk_text(
            text,
            max_words=max_words,
            overlap_words=overlap_words,
            tokenizer=embedder.tokenizer,
            max_tokens=int(embedder.max_seq_length),
        )

    return chunk_text(
        text,
        max_words=max_words,
        overlap_words=overlap_words,
    )


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length non-empty vectors."""
    if not vec_a or not vec_b:
        raise ValueError("Vectors must be non-empty.")
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector lengths must match, got {len(vec_a)} and {len(vec_b)}."
        )

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def compute_similarity_from_vectors(
    resume_vectors: Sequence[Sequence[float]],
    job_vectors: Sequence[Sequence[float]],
) -> float:
    """Compute max-per-job-chunk average cosine similarity in ``[0.0, 1.0]``."""
    if not resume_vectors or not job_vectors:
        return 0.0

    best_scores = [
        max(
            max(0.0, min(1.0, cosine_similarity(job_vec, res_vec)))
            for res_vec in resume_vectors
        )
        for job_vec in job_vectors
    ]
    average = sum(best_scores) / len(best_scores)
    return max(0.0, min(1.0, average))


def embed_text_chunks(
    text: str,
    embedder: Embedder,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> tuple[list[str], list[list[float]]]:
    """Chunk ``text`` for ``embedder`` and return aligned ``(chunks, vectors)``."""
    chunks = chunk_for_embedder(
        text,
        embedder,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    if not chunks:
        return ([], [])

    vectors = embedder.embed(chunks)
    if len(vectors) != len(chunks):
        raise ValueError(
            f"Embedder returned {len(vectors)} vectors for {len(chunks)} texts."
        )

    return (chunks, vectors)


def compute_embedding_similarity(
    resume_text: str,
    job_description: str,
    embedder: Embedder,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> float:
    """Compute max-per-job-chunk average cosine similarity in ``[0.0, 1.0]``.

    Both documents are chunked before embedding so long inputs are never
    passed to the embedder as a single truncated string.
    """
    resume_chunks = chunk_for_embedder(
        resume_text,
        embedder,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    job_chunks = chunk_for_embedder(
        job_description,
        embedder,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    if not resume_chunks or not job_chunks:
        return 0.0

    all_vectors = embedder.embed(resume_chunks + job_chunks)
    expected = len(resume_chunks) + len(job_chunks)
    if len(all_vectors) != expected:
        raise ValueError(
            f"Embedder returned {len(all_vectors)} vectors for {expected} texts."
        )

    resume_vectors = all_vectors[: len(resume_chunks)]
    job_vectors = all_vectors[len(resume_chunks) :]
    return compute_similarity_from_vectors(resume_vectors, job_vectors)
