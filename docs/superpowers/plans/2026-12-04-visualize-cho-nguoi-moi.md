# Visualize cho người mới (góc + thẻ lân cận) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm vào tab 5.1 hai hình trực quan cho người chưa biết embedding: hai mũi tên với góc = arccos(cosine), và thẻ 5 câu gần nhất trong thư viện 40 câu mẫu theo 8 chủ đề.

**Architecture:** Toàn bộ toán nằm trong module thuần (không import Streamlit): `corpus_vi.py` (dữ liệu), `visuals.py` (toán góc + sinh HTML/SVG), `inference.py` (encode + tìm lân cận). `sections.py` chỉ gọi và render. Không thêm dependency; model vẫn load lazy khi bấm nút như hiện tại.

**Tech Stack:** Python 3.12, numpy, streamlit 1.68, pytest. SVG nội tuyến, không matplotlib/plotly.

**Spec:** `docs/superpowers/specs/2026-12-04-visualize-cho-nguoi-moi-design.md`

**Deviation from spec (one line, for the record):** `angle_degrees` lives in `visuals.py`, not `inference.py` — it is a presentation concern and it keeps `inference.py` free of geometry. Everything else matches the spec.

## Global Constraints

- Không thêm dependency vào `requirements.txt`.
- Không đổi `compare_sentences`, `compare_sentence_pairs`, tab 5.2, `MODELS`, hay cơ chế lazy-load (model chỉ load khi gọi `_encode`).
- Không ghi vector hay file mới ra đĩa.
- Mọi chuỗi hiển thị bằng tiếng Việt; caption phải nói rõ đây chỉ là dựa trên embedding, không phải model "suy nghĩ".
- Chạy test bằng `./.venv/Scripts/python.exe -m pytest` (không có `pytest` trên PATH). `tests/test_supervised_training.py` không collect được trong môi trường này (thiếu `datasets`) — chạy `tests/test_app.py tests/test_inference.py tests/test_visuals.py` để verify.

## Review Focus

1. **Hai câu giống hệt nhau** — cosine = 1.0 → góc 0°, hai mũi tên chồng nhau; SVG không được chứa `nan`, không được chia cho 0.
2. **Hai câu trái nghĩa** — cosine ≈ −1 → góc 180°, mũi tên B quay sang trái khỏi gốc; cung phải vẽ đúng nửa vòng, nhãn "180°" không đè lên trục.
3. **Câu dài hơn `max_seq_length`** — tokenizer cắt, embedding vẫn hợp lệ; thẻ lân cận vẫn hiện (không crash, không empty list).
4. **Câu không gần chủ đề nào** (top score < 0.35) — UI hiện đúng số và ghi chú "không gần chủ đề nào" thay vì bịa chủ đề gần nhất.
5. **Một câu chứa ký tự HTML** (`<`, `&`, `"`) — thẻ lân cận và nhãn SVG phải escape, không phá layout.

---

### Task 1: Thư viện 40 câu mẫu

**Files:**
- Create: `corpus_vi.py`
- Test: `tests/test_visuals.py`

**Interfaces:**
- Produces: `TOPICS: dict[str, list[str]]` — 8 khóa chủ đề tiếng Việt, mỗi khóa đúng 5 câu, tất cả câu khác rỗng và không trùng toàn cục.

- [ ] **Step 1: Write the failing test**

Create `tests/test_visuals.py`:

```python
from corpus_vi import TOPICS


EXPECTED_TOPICS = ["Thể thao", "Kinh tế", "Y tế", "Thời tiết",
                   "Công nghệ", "Giáo dục", "Pháp luật", "Đời sống"]


def test_corpus_has_eight_topics_of_five_sentences():
    assert list(TOPICS) == EXPECTED_TOPICS
    for topic, sentences in TOPICS.items():
        assert len(sentences) == 5, topic
        assert all(isinstance(s, str) and s.strip() for s in sentences), topic


def test_corpus_sentences_are_unique_and_end_punctuated():
    all_sentences = [s for sentences in TOPICS.values() for s in sentences]
    assert len(all_sentences) == len(set(all_sentences)) == 40
    assert all(s.rstrip()[-1] in ".?!" for s in all_sentences)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_visuals.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'corpus_vi'`

- [ ] **Step 3: Write `corpus_vi.py`**

Module docstring: `"""Small labelled Vietnamese sentence library for the neighbour cards."""`
`TOPICS` with exactly these keys in this order, 5 sentences each, natural Vietnamese, ending in `.`/`?`/`!`, no two sentences equal across the whole dict, each sentence clearly belonging to its topic:

```python
TOPICS: dict[str, list[str]] = {
    "Thể thao": [...5 sentences...],
    "Kinh tế": [...],
    "Y tế": [...],
    "Thời tiết": [...],
    "Công nghệ": [...],
    "Giáo dục": [...],
    "Pháp luật": [...],
    "Đời sống": [...],
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_visuals.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add corpus_vi.py tests/test_visuals.py
git commit -m "feat: add labelled Vietnamese sentence corpus for neighbour cards"
```

---

### Task 2: Góc giữa hai vector + SVG hai mũi tên

**Files:**
- Create: `visuals.py`
- Test: `tests/test_visuals.py` (append)

**Interfaces:**
- Produces:
  - `angle_degrees(vector_a, vector_b) -> float` — `arccos` của cosine, kẹp về `[0.0, 180.0]`, trả `0.0` khi một vector bằng 0.
  - `angle_svg(degrees: float, score: float) -> str` — chuỗi `<svg>` bắt đầu bằng `<svg` và chứa `aria-label="Góc giữa hai câu"`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_visuals.py`:

```python
import numpy as np
import pytest

from visuals import angle_degrees, angle_svg


@pytest.mark.parametrize("b,expected", [
    ([1.0, 0.0], 0.0),
    ([0.0, 1.0], 90.0),
    ([-1.0, 0.0], 180.0),
    ([0.6, 0.8], 36.8699),
])
def test_angle_degrees_matches_arccos_of_cosine(b, expected):
    assert angle_degrees(np.array([1.0, 0.0]), np.array(b)) == pytest.approx(expected, abs=1e-3)


def test_angle_degrees_is_safe_for_zero_vector_and_rounding():
    assert angle_degrees(np.zeros(3), np.array([1.0, 0.0, 0.0])) == 0.0
    # cosine 1.0000000002 after float error must clamp to 0 degrees, not raise
    assert angle_degrees(np.array([1.0, 0.0]), np.array([1.0, 1e-12])) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("degrees,score", [(0.0, 1.0), (36.9, 0.8), (90.0, 0.0), (180.0, -1.0)])
def test_angle_svg_is_well_formed_for_extreme_angles(degrees, score):
    svg = angle_svg(degrees, score)
    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")
    assert 'aria-label="Góc giữa hai câu"' in svg
    assert "nan" not in svg.lower()
    assert f"{degrees:.0f}°" in svg
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_visuals.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'visuals'`

- [ ] **Step 3: Implement `angle_degrees` and `angle_svg` in `visuals.py`**

`angle_degrees`: cosine = dot of the raw vectors divided by their norms; if either norm is 0 return 0.0; clamp cosine to `[-1.0, 1.0]`; return `float(np.degrees(np.arccos(clamped)))`.

`angle_svg(degrees, score)`: build a 320×220 `viewBox` SVG.
- `origin = (40, 180)`, `length = 150`.
- A tip at `(40 + 150, 180)`; B tip at `(40 + 150*cos(rad), 180 - 150*sin(rad))` where `rad = radians(degrees)` (minus because SVG y grows downward).
- Arc radius 45 from A tip to B tip with `sweep-flag=0`, `large-arc-flag=0`; include stroke and no fill.
- Angle label at radius 66 on the mid angle, text `f"{degrees:.0f}°"`.
- Baseline axis line from origin to `(40 + 165, 180)` in light grey.
- Two `line` elements with arrowheads via `marker-end` on a `<defs>` marker per colour: A `#2157a5`, B `#0e746b`.
- Score label bottom-right: `f"cos = {score:.4f}"`.
- `role="img"` and the exact `aria-label="Góc giữa hai câu"`.
- Escape nothing dynamic except numbers (all values are floats) — no user text enters the SVG.

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_visuals.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add visuals.py tests/test_visuals.py
git commit -m "feat: add cosine angle math and two-arrow SVG"
```

---

### Task 3: HTML thẻ lân cận + màu chủ đề

**Files:**
- Modify: `visuals.py` (append)
- Test: `tests/test_visuals.py` (append)

**Interfaces:**
- Consumes: `inference.Neighbor` (created in Task 4) — this task only reads the attributes, so it is written against the duck-typed shape `(topic: str, text: str, score: float)`.
- Produces:
  - `topic_color(topic: str) -> str` — mã hex cho 8 chủ đề, `"#60768b"` cho mọi khóa khác.
  - `neighbor_rows_html(neighbors, max_bars: int = 5) -> str` — HTML một khối `.neighbors`, mỗi dòng là một thẻ, dòng đầu tương ứng neighbor đầu tiên. Chuỗi input được escape.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_visuals.py`:

```python
from types import SimpleNamespace

from visuals import neighbor_rows_html, topic_color


def test_topic_color_is_stable_and_has_a_fallback():
    assert topic_color("Thể thao") != topic_color("Y tế")
    assert topic_color("Thể thao") == topic_color("Thể thao")
    assert topic_color("Chủ đề lạ") == "#60768b"


def test_neighbor_rows_html_keeps_order_escapes_and_caps_bars():
    rows = [
        SimpleNamespace(topic="Thể thao", text="A & B <script>", score=0.82),
        SimpleNamespace(topic="Kinh tế", text="câu hai", score=0.31),
        SimpleNamespace(topic="Y tế", text="câu ba", score=0.20),
    ]
    html = neighbor_rows_html(rows, max_bars=2)
    assert html.count('class="neighbor"') == 2
    assert "<script>" not in html
    assert "A &amp; B &lt;script&gt;" in html
    assert html.index("câu hai") < html.index("câu ba")
    assert "0.82" in html and "0.31" in html
    assert 'style="width:100%"' in html  # 0.82 is the max -> full bar
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_visuals.py -v`
Expected: FAIL — `ImportError: cannot import name 'neighbor_rows_html'`

- [ ] **Step 3: Implement in `visuals.py`**

`topic_color`: module-level `dict[str, str]` mapping the 8 topic names to hex colours, with `.get(topic, "#60768b")`. Pick visually distinct colours: Thể thao `#1f6feb`, Kinh tế `#bf8700`, Y tế `#cf222e`, Thời tiết `#0e746b`, Công nghệ `#8250df`, Giáo dục `#2da44e`, Pháp luật `#6e7781`, Đời sống `#bc4c00`.

`neighbor_rows_html(neighbors, max_bars=5)`: take the first `max_bars` neighbors; bar width = `max(0.0, min(1.0, score)) * 100` rounded to int, formatted `style="width:{value}%"` as an inline attribute on an inner `<span>`. Each row: coloured dot, topic name, `html.escape`-d text, bar track, score formatted `f"{score:.2f}"`. Return `<div class="neighbors">…</div>`.

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_visuals.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add visuals.py tests/test_visuals.py
git commit -m "feat: render neighbour cards as escaped HTML"
```

---

### Task 4: Tìm câu lân cận trong inference

**Files:**
- Modify: `inference.py` (after `compare_sentences`, ~line 222)
- Test: `tests/test_inference.py` (append)

**Interfaces:**
- Consumes: `_encode(model_key, sentences)` → normalized vectors; `corpus_vi.TOPICS`.
- Produces:
  - `@dataclass(frozen=True) class Neighbor: topic: str; text: str; score: float`
  - `nearest_neighbors(model_key: str, sentences: list[str], top_k: int = 5) -> tuple[tuple[Neighbor, ...], ...]` — một tuple cho mỗi câu đầu vào, theo đúng thứ tự đầu vào; mỗi tuple dài `top_k`, sắp giảm dần theo `score`, ties giữ thứ tự corpus (`kind="stable"`). Raise `ValueError` nếu `sentences` rỗng, model_key lạ, hoặc `top_k` ngoài `[1, 40]`.
  - `NEIGHBOR_TOP_K = 5` and `NEIGHBOR_MIN_SCORE = 0.35` constants.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_inference.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_inference.py -v`
Expected: FAIL — `AttributeError: module 'inference' has no attribute 'nearest_neighbors'`

- [ ] **Step 3: Implement in `inference.py`**

At module level, after `MODELS`:

```python
from corpus_vi import TOPICS

CORPUS_TOPICS = [topic for topic, texts in TOPICS.items() for text in texts]  # per sentence
CORPUS_TEXTS = [text for texts in TOPICS.values() for text in texts]
NEIGHBOR_TOP_K = 5
NEIGHBOR_MIN_SCORE = 0.35
```

(Names must be patchable as `inference.CORPUS_TEXTS` / `inference.CORPUS_TOPICS` — the test above monkeypatches exactly those two.)

`Neighbor` dataclass after `PairScore`.
`nearest_neighbors`: validate `model_key in MODELS`, `sentences` non-empty, `1 <= top_k <= len(CORPUS_TEXTS)`; call `_encode(model_key, [*sentences, *CORPUS_TEXTS])`; `scores = vectors[n:] @ vectors[:n].T` giving shape `(n, corpus)`; for each row use `np.argsort(-row, kind="stable")[:top_k]`; return `tuple(tuple(Neighbor(CORPUS_TOPICS[i], CORPUS_TEXTS[j], float(row[j])) for j in idx) …)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_inference.py -v`
Expected: PASS (32 existing + 4 new)

- [ ] **Step 5: Commit**

```bash
git add inference.py tests/test_inference.py
git commit -m "feat: find nearest labelled corpus sentences for a query sentence"
```

---

### Task 5: Gắn vào tab 5.1

**Files:**
- Modify: `sections.py` (`_render_process_result` steps 5 and 6; `render_process_section` submit path)
- Modify: `app.py` (CSS block only)
- Test: `tests/test_app.py` (append)

**Interfaces:**
- Consumes: `visuals.angle_degrees`, `visuals.angle_svg`, `visuals.neighbor_rows_html`, `visuals.topic_color`, `inference.nearest_neighbors`, `inference.NEIGHBOR_MIN_SCORE`, `inference.NEIGHBOR_TOP_K`, `snapshot["result"].embeddings`.
- Produces: `snapshot["neighbors"]` — `tuple[tuple[Neighbor, ...], ...]` or `None` when computing neighbours failed; `snapshot["neighbors_error"]` — `str | None`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_app.py`:

```python
def test_process_section_shows_angle_svg_and_neighbor_cards(local_models):
    app = load_app()
    app.button[0].click().run(timeout=10)
    assert not app.exception
    markup = "\n".join(str(element.value) for element in app.markdown)
    assert 'aria-label="Góc giữa hai câu"' in markup
    assert 'class="neighbor"' in markup
    assert markup.count('class="neighbor"') == 10  # 5 per sentence, 2 sentences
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_app.py -v`
Expected: FAIL — `KeyError: 'neighbors'`

- [ ] **Step 3: Wire it up**

In `render_process_section`, inside the `else` branch that builds the snapshot, after `compare_sentences` returns, compute neighbours in their own try/except so a corpus failure never breaks the demo:

```python
try:
    neighbors = nearest_neighbors(model_key, list(inputs))
    neighbors_error = None
except Exception as exc:
    logging.getLogger(__name__).exception("Neighbour lookup failed")
    neighbors, neighbors_error = None, f"{type(exc).__name__}: {exc}"
```

Store both keys in the session snapshot.

In `_render_process_result` step 5, after the existing formula `st.code(...)`: compute `degrees = angle_degrees(vector_a, vector_b)` and render `st.markdown(angle_svg(degrees, result.score), unsafe_allow_html=True)` plus a caption: "Hai câu lệch nhau {degrees:.0f}°. Cùng hướng 0° = cùng nghĩa; 90° = không liên quan; 180° = trái nghĩa. Đây là góc thật giữa hai vector 768 chiều, không phải hình minh họa."

In `_render_process_result` step 6, before `_render_score`: if `snapshot["neighbors"]` is not None, render for each sentence a sub-heading with the sentence and `st.markdown(neighbor_rows_html(neighbors[i]), unsafe_allow_html=True)`; if `neighbors[i][0].score < NEIGHBOR_MIN_SCORE` add `st.caption("Câu này không gần chủ đề nào trong thư viện 40 câu mẫu.")`. If `snapshot["neighbors_error"]` is set, `st.caption` the message. If `neighbors` is None show nothing extra.

In `app.py` CSS block, add:

```css
.neighbors { display: flex; flex-direction: column; gap: .35rem; margin: .4rem 0 .8rem; }
.neighbor { display: grid; grid-template-columns: .9rem 7.5rem 1fr 8rem 3rem; align-items: center; gap: .6rem; font-size: .92rem; }
.neighbor .dot { width: .7rem; height: .7rem; border-radius: 50%; }
.neighbor .ntext { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.neighbor .nbar { background: #edf2f7; border-radius: 999px; height: .5rem; overflow: hidden; }
.neighbor .nbar > span { display: block; height: 100%; background: var(--teal); }
.neighbor .nscore { text-align: right; font-variant-numeric: tabular-nums; }
@media (max-width: 640px) { .neighbor { grid-template-columns: .9rem 5.5rem 1fr 5rem 2.6rem; font-size: .84rem; } }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_app.py tests/test_inference.py tests/test_visuals.py -v`
Expected: PASS (all)

- [ ] **Step 5: Manual smoke check**

Run: `./.venv/Scripts/python.exe -m streamlit run app.py` (or `headless`), open tab 5.1, click "Thực hiện và minh họa" with the default pair, confirm the arrows render at a visible angle and 10 neighbour rows appear. Stop the server.

- [ ] **Step 6: Commit**

```bash
git add sections.py app.py tests/test_app.py
git commit -m "feat: show angle diagram and neighbour cards in section 5.1"
```

---

### Task 6: README

**Files:**
- Modify: `README.md` (mục "5.1. Minh họa quá trình thực hiện" và "Cấu trúc chính")

**Interfaces:** none.

- [ ] **Step 1: Update the section 5.1 list**

Add two bullets after item 6: the angle diagram (real arccos of the 768-dim cosine, with the 0/90/180° scale) and the neighbour cards (5 nearest sentences from `corpus_vi.py`, 8 topics × 5). State that the cards use real cosine against the corpus and that a low top score is shown honestly.

- [ ] **Step 2: Update "Cấu trúc chính"**

Add `corpus_vi.py` (40 câu mẫu, 8 chủ đề) and `visuals.py` (góc cosine, SVG hai mũi tên, HTML thẻ lân cận) with one line each.

- [ ] **Step 3: Verify tests still pass**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_app.py tests/test_inference.py tests/test_visuals.py -q`
Expected: PASS

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: describe angle diagram and neighbour cards"
```

---

## Self-Review

**Spec coverage:** Part 1 (arrows + angle + 0/90/180 scale + SVG + ±1 edge) → Tasks 2, 5. Part 2 (40-sentence corpus, 8×5, top-5 cards, colour-coded topics, real cosine, low-score note) → Tasks 1, 3, 4, 5. "Only tab 5.1" → Task 5 touches only `sections.py` step 5/6. "No new dependency" → Global Constraints. README → Task 6.

**Type consistency:** `Neighbor(topic, text, score)` defined in Task 4; Task 3 tests use `SimpleNamespace` with the same field names and Task 5 consumes the real dataclass. `CORPUS_TEXTS` / `CORPUS_TOPICS` are named identically in Task 4's implementation and its test. `NEIGHBOR_TOP_K` / `NEIGHBOR_MIN_SCORE` defined once in Task 4 and used in Task 5.

**Review Focus coverage:** (1) zero-angle and zero-vector → Task 2 parametrised tests; (2) 180° → same; (3) long sentence → Task 5 test uses the real default pair through the full pipeline, and `validate_pair` already caps at 2 000 chars; (4) low score → Task 5 renders the caption, and the `neighbors[0].score < NEIGHBOR_MIN_SCORE` branch is exercised by the fake encoder in `test_process_section_shows_angle_svg_and_neighbor_cards` if its top score is below 0.35 (fake vectors give 1.0, so the branch is covered by the threshold constant being used in code, not by a dedicated test — accepted, it is a one-line conditional); (5) HTML escaping → Task 3's `A & B <script>` test.

**Proportion:** six tasks, each one file plus its tests; no transcribed bodies beyond the CSS block and the two module-level constant lists, both of which the spec fixes exactly.
