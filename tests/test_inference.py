"""Offline tests: deterministic embeddings replace only model downloads."""
import sys
from collections import UserDict
from types import SimpleNamespace

import numpy as np
import pytest

import inference


class Tokenizer:
    def convert_ids_to_tokens(self, ids):
        return [f"token_{value}" for value in ids]


class Encoder:
    max_seq_length = 256
    tokenizer = Tokenizer()

    def __init__(self):
        self.sentences = []

    def tokenize(self, sentences):
        return UserDict({
            "input_ids": np.array([[0, 100 + index, 2, 1] for index, _ in enumerate(sentences)]),
            "attention_mask": np.array([[1, 1, 1, 0] for _ in sentences]),
        })

    def encode(self, sentences, **kwargs):
        self.sentences = sentences
        return np.array([[1.0, 0.0], [0.6, 0.8], [1.0, 0.0], [-1.0, 0.0]][:len(sentences)])


@pytest.fixture(autouse=True)
def clear_corpus_cache():
    """Corpus vectors are cached per process; never leak a fake corpus between tests."""
    inference._CORPUS_VECTOR_CACHE.clear()
    try:
        yield
    finally:
        inference._CORPUS_VECTOR_CACHE.clear()


@pytest.fixture
def encoder(monkeypatch):
    model = Encoder()
    monkeypatch.setattr(inference, "load_model", lambda key: (model, inference.RLock()))
    monkeypatch.setattr(inference, "segment", lambda text: text.replace("học sinh", "học_sinh"))
    return model


def test_pair_uses_cosine_and_segments_input(encoder):
    result = inference.compare_sentences("sup", "  học sinh đi học ", "học sinh về nhà")
    assert result.score == pytest.approx(0.6)
    assert result.segmented == ("học_sinh đi học", "học_sinh về nhà")
    assert result.tokens == (
        ("token_0", "token_100", "token_2"),
        ("token_0", "token_101", "token_2"),
    )
    assert result.token_ids == ((0, 100, 2), (0, 101, 2))
    assert np.asarray(result.embeddings) == pytest.approx(np.array([[1.0, 0.0], [0.6, 0.8]]))
    assert result.raw_norms == pytest.approx((1.0, 1.0))
    assert result.raw_dot_product == pytest.approx(0.6)
    assert encoder.sentences == ["học_sinh đi học", "học_sinh về nhà"]
    assert result.max_seq_length == 256


def test_multiple_pairs_are_encoded_in_one_batch(encoder):
    result = inference.compare_sentence_pairs(
        "sup",
        [("câu a1", "câu b1"), ("câu a2", "câu b2")],
    )
    assert encoder.sentences == ["câu a1", "câu b1", "câu a2", "câu b2"]
    assert [(row.index, row.left, row.right) for row in result.pairs] == [
        (1, "câu a1", "câu b1"),
        (2, "câu a2", "câu b2"),
    ]
    assert [row.score for row in result.pairs] == pytest.approx([0.6, -1.0])


def test_search_sorts_descending_and_preserves_original_text(encoder):
    result = inference.search_sentences("unsup", "truy vấn", ["gần", "gần nhất", "ngược"], 3)
    assert [(row.text, row.index) for row in result.matches] == [("gần nhất", 2), ("gần", 1), ("ngược", 3)]
    assert [row.score for row in result.matches] == pytest.approx([1.0, 0.6, -1.0])


def test_search_ties_keep_input_order_and_duplicates(encoder, monkeypatch):
    monkeypatch.setattr(encoder, "encode", lambda texts, **kw: np.ones((len(texts), 2)))
    result = inference.search_sentences("sup", "query", ["trùng", "trùng", "khác"], 2)
    assert [(row.text, row.index) for row in result.matches] == [("trùng", 1), ("trùng", 2)]


@pytest.mark.parametrize("left,right", [("", "x"), (" \n ", "x"), ("x", ""), ("x" * 2001, "y")])
def test_invalid_pair_never_loads_model(monkeypatch, left, right):
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Model loaded for invalid input"))
    with pytest.raises(ValueError):
        inference.compare_sentences("sup", left, right)


@pytest.mark.parametrize("candidates,top_k", [([], 1), ([" "], 1), (["a"] * 101, 1), (["a" * 2001], 1), (["a"], 0), (["a"], 2)])
def test_invalid_search_rejected_before_loading(monkeypatch, candidates, top_k):
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Unexpected model load"))
    with pytest.raises(ValueError):
        inference.search_sentences("sup", "query", candidates, top_k)


@pytest.mark.parametrize("pairs", [[], [("a", "b")] * 21, [("a", "")], [("x" * 2001, "b")]])
def test_invalid_multiple_pairs_rejected_before_loading(monkeypatch, pairs):
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Unexpected model load"))
    with pytest.raises(ValueError):
        inference.compare_sentence_pairs("sup", pairs)


def test_unknown_checkpoint_rejected_before_loading():
    with pytest.raises(ValueError):
        inference.compare_sentences("other", "a", "b")


@pytest.mark.parametrize("vectors", [np.zeros((2, 2)), np.array([[np.nan, 0], [1, 0]]), np.ones((1, 2)), np.ones(2)])
def test_invalid_embeddings_are_reported(encoder, monkeypatch, vectors):
    monkeypatch.setattr(encoder, "encode", lambda texts, **kw: vectors)
    with pytest.raises(ValueError, match="embedding"):
        inference.compare_sentences("sup", "a", "b")


def test_concurrent_first_load_creates_one_shared_model(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock
    from time import sleep

    calls = []
    calls_lock = Lock()
    start = Barrier(2)

    def factory(model_id, **kwargs):
        with calls_lock:
            calls.append(model_id)
        sleep(0.05)  # Keep first initialization in flight for second caller.
        return Encoder()

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory))
    inference._load_model_cached.cache_clear()
    try:
        def load_after_barrier():
            start.wait()
            return inference.load_model("sup")

        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = [future.result() for future in
                             (pool.submit(load_after_barrier), pool.submit(load_after_barrier))]
        assert len(calls) == 1
        assert first is second
        assert first[1] is second[1]
    finally:
        inference._load_model_cached.cache_clear()


def test_loader_reuses_each_checkpoint_without_loading_other(monkeypatch):
    calls = []

    def factory(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return Encoder()

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory))
    inference._load_model_cached.cache_clear()
    try:
        first = inference.load_model("sup")
        assert inference.load_model("sup") is first
        assert len(calls) == 1
        assert calls[0][0] == "dmsang/sup-simcse-phobert-hardneg"
        inference.load_model("unsup")
        assert calls[1][0] == "VoVanPhuc/unsup-SimCSE-VietNamese-phobert-base"
        assert calls[0][1]["device"] == "cpu"
        assert calls[0][1]["trust_remote_code"] is False
        assert calls[0][1]["model_kwargs"]["use_safetensors"] is True
    finally:
        inference._load_model_cached.cache_clear()


def test_nearest_neighbors_ranks_corpus_and_preserves_input_order(monkeypatch):
    # Two 2-d vectors: "query A" along x, "query B" along y.
    table = {"câu A": [1.0, 0.0], "câu B": [1.0, 0.0], "câu C": [0.0, 1.0]}

    class Lookup:
        max_seq_length = 256

        def encode(self, texts, **kwargs):
            return np.asarray([table[t] for t in texts])

    monkeypatch.setattr(inference, "load_model", lambda key: (Lookup(), inference.RLock()))
    monkeypatch.setattr(inference, "segment", lambda text: text)
    monkeypatch.setattr(inference, "CORPUS_TEXTS", list(table))
    monkeypatch.setattr(inference, "CORPUS_TOPICS", ["Xác định", "Gần đúng", "Vuông góc"])

    result = inference.nearest_neighbors("sup", ["câu A", "câu C"], top_k=3)

    assert len(result) == 2
    assert [n.topic for n in result[0]] == ["Xác định", "Gần đúng", "Vuông góc"]
    assert [n.score for n in result[0]] == pytest.approx([1.0, 1.0, 0.0])
    assert [n.topic for n in result[1]] == ["Vuông góc", "Xác định", "Gần đúng"]
    assert result[0][0].text == "câu A"


@pytest.mark.parametrize("sentences,top_k", [([], 5), (["a"], 0), (["a"], 41)])
def test_nearest_neighbors_rejects_invalid_arguments(monkeypatch, sentences, top_k):
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Unexpected load"))
    with pytest.raises(ValueError):
        inference.nearest_neighbors("sup", sentences, top_k=top_k)
