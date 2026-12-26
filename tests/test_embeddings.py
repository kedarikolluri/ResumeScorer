"""Unit tests for chunked embeddings and cosine similarity scoring."""

from __future__ import annotations

import re

import pytest
from conftest import TokenBagEmbedder

from resume_matcher.embeddings import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_WORDS,
    Embedder,
    SentenceTransformerEmbedder,
    _count_tokens,
    chunk_for_embedder,
    chunk_text,
    compute_embedding_similarity,
    compute_similarity_from_vectors,
    cosine_similarity,
    embed_text_chunks,
)


class _StubEmbedder:
    """Returns predetermined vectors and records calls."""

    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return self._vectors


def test_chunk_text_multiline_respects_max_words() -> None:
    lines = [f"line{i} alpha beta gamma" for i in range(12)]
    text = "\n\n".join(lines)

    chunks = chunk_text(text, max_words=10, overlap_words=2)

    assert len(chunks) == 6
    for chunk in chunks:
        word_count = len(chunk.split())
        assert 1 <= word_count <= 10


def test_chunk_text_long_paragraph_sliding_window_overlap_and_no_redundancy() -> None:
    words = [f"w{i}" for i in range(10)]
    text = " ".join(words)

    chunks = chunk_text(text, max_words=6, overlap_words=2)

    assert chunks == [
        "w0 w1 w2 w3 w4 w5",
        "w4 w5 w6 w7 w8 w9",
    ]
    for chunk in chunks:
        assert 1 <= len(chunk.split()) <= 6

    # Check overlap explicitly
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]


def test_chunk_text_long_paragraph_partial_tail_chunk() -> None:
    words = [f"tok{i}" for i in range(12)]
    chunks = chunk_text(" ".join(words), max_words=6, overlap_words=2)

    assert chunks == [
        "tok0 tok1 tok2 tok3 tok4 tok5",
        "tok4 tok5 tok6 tok7 tok8 tok9",
        "tok8 tok9 tok10 tok11",
    ]
    for chunk in chunks:
        assert 1 <= len(chunk.split()) <= 6


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t  \n"])
def test_chunk_text_empty_or_whitespace(text: str) -> None:
    assert chunk_text(text) == []


@pytest.mark.parametrize(
    ("max_words", "overlap_words"),
    [
        (0, 0),
        (-5, 0),
        (10, -1),
        (10, 10),
        (10, 15),
    ],
)
def test_chunk_text_invalid_parameters(max_words: int, overlap_words: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some words", max_words=max_words, overlap_words=overlap_words)


def test_cosine_similarity_cases() -> None:
    assert cosine_similarity([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 2.0], [0.0, 0.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.0)


def test_cosine_similarity_validation_errors() -> None:
    with pytest.raises(ValueError):
        cosine_similarity([], [])
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [])
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])


def test_compute_embedding_similarity_exact_max_per_job_chunk_average() -> None:
    # 3 resume chunks, 2 job chunks
    resume_text = "r1\nr2\nr3"
    job_text = "j1\nj2"

    # With max_words=1, overlap_words=0: 3 resume chunks + 2 job chunks = 5 chunks total.
    resume_vecs = [
        [1.0, 0.0],  # r1
        [0.6, 0.8],  # r2
        [-1.0, 0.0],  # r3
    ]
    job_vecs = [
        [1.0, 0.0],  # j1 -> max sim with r1 (1.0), r2 (0.6), r3 (-1.0 -> 0.0) => 1.0
        [0.0, 1.0],  # j2 -> max sim with r1 (0.0), r2 (0.8), r3 (0.0) => 0.8
    ]
    stub = _StubEmbedder(resume_vecs + job_vecs)

    score = compute_embedding_similarity(
        resume_text,
        job_text,
        stub,
        max_words=1,
        overlap_words=0,
    )

    assert len(stub.calls) == 1
    assert stub.calls[0] == ["r1", "r2", "r3", "j1", "j2"]
    assert score == pytest.approx((1.0 + 0.8) / 2.0)


def test_compute_embedding_similarity_mismatched_vector_count_raises() -> None:
    stub = _StubEmbedder([[1.0, 0.0]])  # expects 2 vectors
    with pytest.raises(ValueError):
        compute_embedding_similarity("resume", "job", stub)


def test_compute_embedding_similarity_long_resume_tail_match() -> None:
    filler_line = (
        "horticulture greenhouse irrigation compost seedlings "
        "pruning orchard botanical mulch harvest"
    )
    filler = "\n".join([filler_line] * 60)  # 600 words of unrelated filler

    resume_a = f"{filler}\nclosing logistics inventory warehouse scheduling forklift"
    resume_b = (
        f"{filler}\n"
        "Senior backend engineer building Python FastAPI microservices "
        "and optimizing PostgreSQL database queries in production."
    )
    jd = (
        "Seeking a backend engineer with strong Python, FastAPI, "
        "and PostgreSQL database experience."
    )

    chunks_b = chunk_text(resume_b)
    assert len(chunks_b) > 1
    assert all(1 <= len(chunk.split()) <= DEFAULT_MAX_WORDS for chunk in chunks_b)

    embedder = TokenBagEmbedder(max_tokens=120)
    score_a = compute_embedding_similarity(resume_a, jd, embedder)
    score_b = compute_embedding_similarity(resume_b, jd, embedder)

    assert score_b > score_a + 0.2
    assert embedder.seen_texts
    assert all(len(text.split()) <= DEFAULT_MAX_WORDS for text in embedder.seen_texts)


@pytest.mark.parametrize(
    ("resume_text", "jd_text"),
    [
        ("", "Python FastAPI engineer"),
        ("   \n\t ", "Python FastAPI engineer"),
        ("Python FastAPI engineer", ""),
        ("Python FastAPI engineer", "   \n "),
    ],
)
def test_compute_embedding_similarity_empty_inputs_skip_embedder(
    resume_text: str,
    jd_text: str,
) -> None:
    stub = _StubEmbedder([])
    score = compute_embedding_similarity(resume_text, jd_text, stub)

    assert score == 0.0
    assert stub.calls == []


def test_sentence_transformer_embedder_lazy_and_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    default_embedder = SentenceTransformerEmbedder()
    assert isinstance(default_embedder, Embedder)
    assert default_embedder.model_name == DEFAULT_EMBEDDING_MODEL
    assert default_embedder._model is None
    assert default_embedder.embed([]) == []
    assert default_embedder._model is None

    monkeypatch.setenv("EMBEDDING_MODEL", "custom-test-model")
    env_embedder = SentenceTransformerEmbedder()
    assert env_embedder.model_name == "custom-test-model"
    assert env_embedder._model is None

    explicit_embedder = SentenceTransformerEmbedder(model_name="explicit-model")
    assert explicit_embedder.model_name == "explicit-model"
    assert explicit_embedder._model is None


class _SubwordMockTokenizer:
    """Offline tokenizer mimicking subword splitting for punctuation, camelCase, and long URLs."""

    _PATTERN = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+|[^\w\s]")

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tokens: list[int] = []
        for piece in self._PATTERN.findall(text):
            # Split long alphanumeric chunks into 4-char subword pieces
            for start in range(0, len(piece), 4):
                tokens.append(hash(piece[start : start + 4]) % 30000)
        if add_special_tokens:
            return [101, *tokens, 102]  # [CLS] ... [SEP]
        return tokens


class _TokenAwareStubEmbedder:
    """Offline embedder exposing ``tokenizer`` and ``max_seq_length``."""

    def __init__(self, tokenizer: _SubwordMockTokenizer, max_seq_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]


def test_embedding_constants() -> None:
    assert DEFAULT_EMBEDDING_DIM == 384
    assert DEFAULT_MAX_TOKENS == 256


def test_compute_similarity_from_vectors_empty_and_exact_match() -> None:
    assert compute_similarity_from_vectors([], [[1.0, 0.0]]) == 0.0
    assert compute_similarity_from_vectors([[1.0, 0.0]], []) == 0.0
    assert compute_similarity_from_vectors([], []) == 0.0

    resume_vecs = [
        [1.0, 0.0],
        [0.6, 0.8],
        [-1.0, 0.0],
    ]
    job_vecs = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]
    expected = compute_similarity_from_vectors(resume_vecs, job_vecs)
    stub = _StubEmbedder(resume_vecs + job_vecs)
    via_embed = compute_embedding_similarity(
        "r1\nr2\nr3",
        "j1\nj2",
        stub,
        max_words=1,
        overlap_words=0,
    )
    assert expected == pytest.approx(0.9)
    assert via_embed == pytest.approx(expected)


def test_embed_text_chunks_aligned_and_empty() -> None:
    stub = _StubEmbedder([[1.0, 0.0], [0.0, 1.0]])
    chunks, vectors = embed_text_chunks("alpha\nbeta", stub, max_words=1, overlap_words=0)
    assert chunks == ["alpha", "beta"]
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert len(chunks) == len(vectors)

    empty_stub = _StubEmbedder([])
    assert embed_text_chunks("   \n\t ", empty_stub) == ([], [])
    assert empty_stub.calls == []

    bad_stub = _StubEmbedder([[1.0, 0.0]])
    with pytest.raises(ValueError):
        embed_text_chunks("alpha\nbeta", bad_stub, max_words=1, overlap_words=0)


@pytest.mark.parametrize("max_tokens", [32, 256])
def test_chunk_text_enforces_tokenizer_max_tokens(max_tokens: int) -> None:
    tokenizer = _SubwordMockTokenizer()
    long_url = "https://example.com/" + "/".join(
        [f"segmentCamelCase{i}" for i in range(25)]
    )
    assert len(long_url) >= 400
    text = "\n".join(
        [
            "Built distributedMicroserviceAPIs with Python/FastAPI, PostgreSQL-16, and Docker/K8s!",
            long_url,
            " ".join(
                [
                    f"camelCaseToken{i}(arg_a,arg_b)->result[{i}];"
                    for i in range(40)
                ]
            ),
        ]
    )

    chunks = chunk_text(
        text,
        max_words=DEFAULT_MAX_WORDS,
        overlap_words=20,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
    )

    assert len(chunks) > 1
    for chunk in chunks:
        assert _count_tokens(chunk, tokenizer) <= max_tokens


def test_chunk_text_invalid_max_tokens_raises() -> None:
    tokenizer = _SubwordMockTokenizer()
    with pytest.raises(ValueError, match="max_tokens"):
        chunk_text("some text", tokenizer=tokenizer, max_tokens=3)


def test_chunk_for_embedder_enforces_tokenizer_and_max_seq_length() -> None:
    tokenizer = _SubwordMockTokenizer()
    embedder = _TokenAwareStubEmbedder(tokenizer=tokenizer, max_seq_length=32)
    long_url = "https://api.example.org/v2/" + "a1b2c3d4/" * 45
    text = f"Developed cloudNativeServices using FastAPI+PostgreSQL {long_url}"

    chunks = chunk_for_embedder(text, embedder)
    assert len(chunks) > 1
    assert all(_count_tokens(chunk, tokenizer) <= 32 for chunk in chunks)

    score = compute_embedding_similarity(text, "FastAPI PostgreSQL services", embedder)
    assert 0.0 <= score <= 1.0
    assert embedder.calls
    assert all(
        _count_tokens(sent, tokenizer) <= 32
        for call in embedder.calls
        for sent in call
    )
