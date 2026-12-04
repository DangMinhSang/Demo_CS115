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

import numpy as np
import pytest

from visuals import angle_degrees, angle_svg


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
