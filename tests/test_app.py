from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import inference

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class Tokenizer:
    def convert_ids_to_tokens(self, ids):
        return [f"tok_{value}" for value in ids]


class Encoder:
    max_seq_length = 256
    tokenizer = Tokenizer()

    def tokenize(self, texts):
        return {
            "input_ids": np.array([[0, 10 + index, 2] for index, _ in enumerate(texts)]),
            "attention_mask": np.ones((len(texts), 3), dtype=int),
        }

    def encode(self, texts, **kwargs):
        rows = [[1.0, 0.0]]
        rows.extend([[0.6, 0.8]] * (len(texts) - 1))
        return np.asarray(rows)


@pytest.fixture(autouse=True)
def clear_corpus_cache():
    """The per-process corpus cache must not carry fake encoders across tests."""
    inference._CORPUS_VECTOR_CACHE.clear()
    try:
        yield
    finally:
        inference._CORPUS_VECTOR_CACHE.clear()


@pytest.fixture
def local_models(monkeypatch):
    monkeypatch.setattr(inference, "segment", lambda text: text)
    monkeypatch.setattr(inference, "load_model", lambda key: (Encoder(), inference.RLock()))


def load_app():
    return AppTest.from_file(APP, default_timeout=10).run()


def result_frames(app):
    return [frame for frame in app.dataframe if frame.key != "comparison_editor"]


def test_initial_page_contains_only_two_main_sections_and_loads_no_model(monkeypatch):
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Unexpected download"))
    app = load_app()
    assert not app.exception
    assert len(app.tabs) == 2
    assert len(app.button) == 2
    assert len(app.data_editor) == 1
    assert "5.1. Minh họa quá trình thực hiện" in app.tabs[0].label
    assert "5.2. So sánh độ tương đồng giữa các câu" in app.tabs[1].label


def test_process_section_displays_actual_tokens_vectors_and_score(local_models):
    app = load_app()
    app.button[0].click().run(timeout=10)
    assert not app.exception
    snapshot = app.session_state["process_result"]
    result = snapshot["result"]
    assert result.score == pytest.approx(0.6)
    assert result.tokens[0] == ("tok_0", "tok_10", "tok_2")
    assert result.token_ids[1] == (0, 11, 2)
    assert result.embeddings[0] == pytest.approx((1.0, 0.0))
    assert app.metric[0].value == "0.6000"
    assert len(result_frames(app)) == 2


def test_blank_process_input_is_rejected_before_model_load(monkeypatch):
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Unexpected download"))
    app = load_app()
    app.text_area(key="process_left").set_value("  ")
    app.button[0].click().run(timeout=10)
    assert not app.exception
    assert app.error
    assert "process_result" not in app.session_state


def test_process_snapshot_does_not_change_until_resubmitted(local_models, monkeypatch):
    app = load_app()
    app.button[0].click().run(timeout=10)
    original = app.session_state["process_result"]["inputs"]
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Unexpected rerun"))
    app.text_area(key="process_left").set_value("Câu đã sửa nhưng chưa gửi").run(timeout=10)
    assert not app.exception
    assert app.session_state["process_result"]["inputs"] == original


def test_comparison_section_renders_four_pairs_for_both_models(local_models):
    app = load_app()
    app.button[1].click().run(timeout=10)
    assert not app.exception
    snapshot = app.session_state["comparison_result"]
    assert set(snapshot["outputs"]) == {"sup", "unsup"}
    assert len(snapshot["inputs"]) == 4
    frame = result_frames(app)[0].value
    assert len(frame) == 4
    assert "SimCSE có giám sát" in frame.columns
    assert "SimCSE không giám sát" in frame.columns


def test_one_model_failure_preserves_other_comparison(local_models, monkeypatch):
    def load(key):
        if key == "sup":
            raise OSError("Network unavailable")
        return Encoder(), inference.RLock()

    monkeypatch.setattr(inference, "load_model", load)
    app = load_app()
    app.button[1].click().run(timeout=10)
    assert not app.exception
    snapshot = app.session_state["comparison_result"]
    assert "unsup" in snapshot["outputs"]
    assert "sup" in snapshot["errors"]
    frame = result_frames(app)[0].value
    assert "SimCSE không giám sát" in frame.columns
    assert app.error


def test_comparison_requires_at_least_one_model(monkeypatch):
    monkeypatch.setattr(inference, "load_model", lambda key: pytest.fail("Unexpected download"))
    app = load_app()
    app.multiselect[0].set_value([]).run(timeout=10)
    app.button[1].click().run(timeout=10)
    assert not app.exception
    assert app.error
    assert "comparison_result" not in app.session_state


def test_process_section_shows_angle_svg_and_neighbor_cards(local_models):
    app = load_app()
    app.button[0].click().run(timeout=10)
    assert not app.exception
    markup = "\n".join(str(element.value) for element in app.markdown)
    assert 'aria-label="Góc giữa hai câu"' in markup
    assert '<div class="neighbor">' in markup
    assert markup.count('<div class="neighbor">') == 10  # 5 per sentence, 2 sentences
    snapshot = app.session_state["process_result"]
    assert len(snapshot["neighbors"]) == 2
    assert len(snapshot["neighbors"][0]) == 5
    assert snapshot["neighbors_error"] is None


def test_process_section_survives_neighbor_failure(local_models, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("corpus encode failed")

    monkeypatch.setattr(inference, "nearest_neighbors", boom)
    app = load_app()
    app.button[0].click().run(timeout=10)
    assert not app.exception
    snapshot = app.session_state["process_result"]
    assert snapshot["neighbors"] is None
    assert "corpus encode failed" in snapshot["neighbors_error"]
    assert app.metric[0].value == "0.6000"  # the six-step demo still renders


def test_process_section_explains_overlapping_arrows(local_models, monkeypatch):
    class IdenticalEncoder(Encoder):
        def encode(self, texts, **kwargs):
            return np.asarray([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(
        inference, "load_model", lambda key: (IdenticalEncoder(), inference.RLock())
    )
    app = load_app()
    app.button[0].click().run(timeout=10)
    assert not app.exception
    infos = " ".join(str(element.value) for element in app.info)
    assert "chồng khít" in infos


def test_neighbor_caption_uses_corpus_size_and_reads_after_rows(local_models, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(
        inference, "nearest_neighbors",
        lambda key, sentences, top_k=5: tuple(
            (SimpleNamespace(topic="Thể thao", text="câu mẫu", score=0.10),)
            for _ in sentences
        ),
    )
    app = load_app()
    app.button[0].click().run(timeout=10)
    assert not app.exception
    captions = " ".join(str(element.value) for element in app.caption)
    assert str(len(inference.CORPUS_TEXTS)) in captions
    assert "5 câu trên là gần nhất" in captions
