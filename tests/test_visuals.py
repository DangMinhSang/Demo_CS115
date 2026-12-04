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
import re
from types import SimpleNamespace

import numpy as np
import pytest

from visuals import (
    angle_degrees,
    angle_scale_html,
    angle_svg,
    neighbor_rows_html,
    topic_color,
)


@pytest.mark.parametrize("b,expected", [
    ([1.0, 0.0], 0.0),
    ([0.0, 1.0], 90.0),
    ([-1.0, 0.0], 180.0),
    ([0.8, 0.6], 36.8699),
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


@pytest.mark.parametrize("degrees", [0.0, 36.9, 90.0, 135.0, 180.0])
def test_angle_svg_stays_inside_its_viewbox(degrees):
    svg = angle_svg(degrees, 0.5)
    coords = [
        (axis, float(value))
        for axis, value in re.findall(r'(x|y|x1|x2|y1|y2)="(-?[\d.]+)"', svg)
    ]
    assert coords, "no coordinate attributes found"
    xs = [value for axis, value in coords if axis.startswith("x")]
    ys = [value for axis, value in coords if axis.startswith("y")]
    assert all(0.0 <= value <= 360.0 for value in xs)
    assert all(0.0 <= value <= 230.0 for value in ys)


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
    assert html.index("A &amp; B &lt;script&gt;") < html.index("câu hai")
    assert "câu ba" not in html  # max_bars=2 caps the rendered rows
    assert "0.82" in html and "0.31" in html
    assert 'style="width:82%"' in html  # bar length follows the cosine itself
    assert 'style="width:31%"' in html


@pytest.mark.parametrize(
    "degrees,pct", [(0.0, 0), (90.0, 50), (180.0, 100), (-10.0, 0), (200.0, 100)]
)
def test_angle_scale_places_pointer(degrees, pct):
    html = angle_scale_html(degrees)
    assert f'left:{pct}%' in html
    assert 'aria-label="Thang tham chiếu 0, 90, 180 độ"' in html
    assert html.count("<span>") == 3
