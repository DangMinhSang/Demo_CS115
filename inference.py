"""Local PhoBERT + SimCSE inference shared by the Streamlit demonstrations."""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from threading import RLock
from time import perf_counter

import numpy as np

from corpus_vi import TOPICS


MODELS = {
    "sup": "dmsang/sup-simcse-phobert-hardneg",
    "unsup": "VoVanPhuc/unsup-SimCSE-VietNamese-phobert-base",
}
MAX_CHARS = 2000
MAX_CANDIDATES = 100
MAX_PAIRS = 20
_CORPUS_PAIRS = [(topic, text) for topic, texts in TOPICS.items() for text in texts]
CORPUS_TOPICS = [topic for topic, _ in _CORPUS_PAIRS]  # per sentence
CORPUS_TEXTS = [text for _, text in _CORPUS_PAIRS]
NEIGHBOR_TOP_K = 5
NEIGHBOR_MIN_SCORE = 0.35


@dataclass(frozen=True)
class PairResult:
    score: float
    segmented: tuple[str, str]
    tokens: tuple[tuple[str, ...], tuple[str, ...]]
    token_ids: tuple[tuple[int, ...], tuple[int, ...]]
    embeddings: tuple[tuple[float, ...], tuple[float, ...]]
    raw_norms: tuple[float, float]
    raw_dot_product: float
    elapsed: float
    max_seq_length: int


@dataclass(frozen=True)
class PairScore:
    index: int
    left: str
    right: str
    score: float


@dataclass(frozen=True)
class Neighbor:
    topic: str
    text: str
    score: float


@dataclass(frozen=True)
class MultiPairResult:
    pairs: tuple[PairScore, ...]
    elapsed: float
    max_seq_length: int


@dataclass(frozen=True)
class Match:
    index: int  # One-based position in submitted candidate list.
    text: str
    score: float


@dataclass(frozen=True)
class SearchResult:
    matches: tuple[Match, ...]
    elapsed: float
    max_seq_length: int


def validate_text(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("Vui lòng nhập câu, không chỉ khoảng trắng.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Mỗi câu tối đa {MAX_CHARS:,} ký tự.")
    return text


def validate_pair(left: str, right: str) -> tuple[str, str]:
    return validate_text(left), validate_text(right)


def validate_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not 1 <= len(pairs) <= MAX_PAIRS:
        raise ValueError(f"Nhập từ 1 đến {MAX_PAIRS} cặp câu.")
    validated = []
    for index, (left, right) in enumerate(pairs, start=1):
        try:
            validated.append(validate_pair(left, right))
        except ValueError as exc:
            raise ValueError(f"Cặp {index}: {exc}") from exc
    return validated


def validate_search(query: str, candidates: list[str], top_k: int) -> tuple[str, list[str]]:
    query = validate_text(query)
    if not 1 <= len(candidates) <= MAX_CANDIDATES:
        raise ValueError(f"Nhập từ 1 đến {MAX_CANDIDATES} câu ứng viên, mỗi câu một dòng.")
    candidates = [validate_text(text) for text in candidates]
    if not 1 <= top_k <= len(candidates):
        raise ValueError("Số kết quả phải nằm trong số câu ứng viên.")
    return query, candidates


def segment(text: str) -> str:
    from pyvi.ViTokenizer import tokenize

    return tokenize(text)


@lru_cache(maxsize=2)
def _load_model_cached(model_key: str):
    if model_key not in MODELS:
        raise ValueError("Model không hợp lệ.")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        MODELS[model_key],
        device="cpu",
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    return model, RLock()


_MODEL_LOAD_LOCK = RLock()


def load_model(model_key: str):
    if model_key not in MODELS:
        raise ValueError("Model không hợp lệ.")
    # lru_cache protects its dictionary, but may execute duplicate concurrent misses.
    # Serialize initialization so all sessions share one heavyweight checkpoint.
    with _MODEL_LOAD_LOCK:
        return _load_model_cached(model_key)


def _as_rows(value) -> list[list[int]]:
    """Convert a tensor/array/list returned by a tokenizer into Python rows."""
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _tokenize_for_display(model, sentences: list[str]):
    """Return the model's real input tokens when its public tokenizer exposes them."""
    if hasattr(model, "preprocess"):
        encoded = model.preprocess(sentences)
    elif hasattr(model, "tokenize"):
        encoded = model.tokenize(sentences)
    else:
        empty = tuple(() for _ in sentences)
        return empty, empty
    if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
        empty = tuple(() for _ in sentences)
        return empty, empty

    id_rows = _as_rows(encoded["input_ids"])
    mask_rows = _as_rows(encoded.get("attention_mask"))
    tokenizer = getattr(model, "tokenizer", None)
    token_rows = []
    kept_id_rows = []
    for row_index, ids in enumerate(id_rows):
        mask = mask_rows[row_index] if row_index < len(mask_rows) else [1] * len(ids)
        kept_ids = tuple(int(token_id) for token_id, active in zip(ids, mask) if active)
        kept_id_rows.append(kept_ids)
        if tokenizer is not None and hasattr(tokenizer, "convert_ids_to_tokens"):
            token_rows.append(tuple(str(token) for token in tokenizer.convert_ids_to_tokens(list(kept_ids))))
        else:
            token_rows.append(())
    while len(token_rows) < len(sentences):
        token_rows.append(())
        kept_id_rows.append(())
    return tuple(token_rows), tuple(kept_id_rows)


def _encode(model_key: str, sentences: list[str], include_tokens: bool = False):
    if model_key not in MODELS:
        raise ValueError("Model không hợp lệ.")
    segmented = [segment(text) for text in sentences]
    model, lock = load_model(model_key)
    # A cached model is shared by Streamlit sessions; serialize its use.
    with lock:
        if include_tokens:
            tokens, token_ids = _tokenize_for_display(model, segmented)
        else:
            empty = tuple(() for _ in sentences)
            tokens, token_ids = empty, empty
        raw_vectors = np.asarray(model.encode(
            segmented, batch_size=16, convert_to_numpy=True, show_progress_bar=False,
        ), dtype=np.float64)
    if (raw_vectors.ndim != 2 or raw_vectors.shape[0] != len(sentences)
            or not np.isfinite(raw_vectors).all()):
        raise ValueError("Model trả về embedding không hợp lệ. Thử tải lại model.")
    norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Model trả về embedding rỗng hoặc không hữu hạn.")
    normalized = raw_vectors / norms
    return (
        normalized,
        raw_vectors,
        tuple(segmented),
        tokens,
        token_ids,
        tuple(float(value) for value in norms[:, 0]),
        int(model.max_seq_length),
    )


_CORPUS_VECTOR_CACHE: dict[str, np.ndarray] = {}


def corpus_vectors(model_key: str) -> np.ndarray:
    """Normalized embeddings of CORPUS_TEXTS, encoded once per model per process."""
    if model_key not in MODELS:
        raise ValueError("Model không hợp lệ.")
    if model_key not in _CORPUS_VECTOR_CACHE:
        vectors, _, _, _, _, _, _ = _encode(model_key, list(CORPUS_TEXTS))
        _CORPUS_VECTOR_CACHE[model_key] = vectors
    return _CORPUS_VECTOR_CACHE[model_key]


def compare_sentences(model_key: str, left: str, right: str) -> PairResult:
    left, right = validate_pair(left, right)
    started = perf_counter()
    vectors, raw, segmented, tokens, token_ids, norms, limit = _encode(
        model_key, [left, right], include_tokens=True,
    )
    raw_dot = float(raw[0] @ raw[1])
    score = float(np.clip(raw_dot / (norms[0] * norms[1]), -1.0, 1.0))
    embeddings = (tuple(float(x) for x in vectors[0]), tuple(float(x) for x in vectors[1]))
    return PairResult(
        score, (segmented[0], segmented[1]), (tokens[0], tokens[1]),
        (token_ids[0], token_ids[1]), embeddings, (norms[0], norms[1]),
        raw_dot, perf_counter() - started, limit,
    )


def nearest_neighbors(model_key: str, sentences: list[str], top_k: int = 5) -> tuple[tuple[Neighbor, ...], ...]:
    if model_key not in MODELS:
        raise ValueError("Model không hợp lệ.")
    if not sentences:
        raise ValueError("Vui lòng nhập ít nhất một câu.")
    if not 1 <= top_k <= len(CORPUS_TEXTS):
        raise ValueError(f"Số câu lân cận phải từ 1 đến {len(CORPUS_TEXTS)}.")
    corpus = corpus_vectors(model_key)
    vectors, _, _, _, _, _, _ = _encode(model_key, list(sentences))
    scores = vectors @ corpus.T  # (queries, corpus)
    return tuple(
        tuple(
            Neighbor(CORPUS_TOPICS[j], CORPUS_TEXTS[j], float(row[j]))
            for j in np.argsort(-row, kind="stable")[:top_k]
        )
        for row in scores
    )


def compare_sentence_pairs(model_key: str, pairs: list[tuple[str, str]]) -> MultiPairResult:
    pairs = validate_pairs(pairs)
    started = perf_counter()
    sentences = [sentence for pair in pairs for sentence in pair]
    vectors, _, _, _, _, _, limit = _encode(model_key, sentences)
    scores = np.clip(np.sum(vectors[0::2] * vectors[1::2], axis=1), -1.0, 1.0)
    results = tuple(
        PairScore(index, left, right, float(score))
        for index, ((left, right), score) in enumerate(zip(pairs, scores), start=1)
    )
    return MultiPairResult(results, perf_counter() - started, limit)


def search_sentences(model_key: str, query: str, candidates: list[str], top_k: int) -> SearchResult:
    query, candidates = validate_search(query, candidates, top_k)
    started = perf_counter()
    vectors, _, _, _, _, _, limit = _encode(model_key, [query, *candidates])
    scores = np.clip(vectors[1:] @ vectors[0], -1.0, 1.0)
    indices = np.argsort(-scores, kind="stable")[:top_k]
    matches = tuple(Match(int(i) + 1, candidates[i], float(scores[i])) for i in indices)
    return SearchResult(matches, perf_counter() - started, limit)
