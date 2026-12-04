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
