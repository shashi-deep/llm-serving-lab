import importlib.util
import sys
from pathlib import Path
from statistics import median

import pytest

spec = importlib.util.spec_from_file_location("semcache", Path(__file__).parents[1] / "semcache.py")
semcache = importlib.util.module_from_spec(spec)
sys.modules["semcache"] = semcache
spec.loader.exec_module(semcache)

agree = semcache.details_agree


@pytest.fixture(scope="module")
def lookups():
    return semcache.look_up_all()


def kind(lookups, *kinds):
    return [x.similarity for x in lookups if x.question.kind in kinds]


def test_the_question_set_is_complete_and_has_no_duplicates():
    questions = semcache.load_questions()
    kinds = [q.kind for q in questions]
    assert (kinds.count("cached"), kinds.count("same"), kinds.count("unrelated")) == (40, 80, 20)
    assert len(questions) == 220
    assert len({q.text for q in questions}) == 220


def test_look_alikes_are_closer_than_paraphrases(lookups):
    paraphrases = kind(lookups, "same")
    look_alikes = kind(lookups, "number", "object", "opposite", "swap", "negation", "scope")
    assert len(look_alikes) == 80
    assert median(look_alikes) > median(paraphrases)
    assert max(look_alikes) > max(paraphrases)


def test_no_threshold_makes_most_hits_right(lookups):
    for step in range(50, 100):
        s = semcache.score(lookups, step / 100)
        assert s.right <= s.wrong


def test_the_detail_check_removes_wrong_hits_but_also_some_right_ones(lookups):
    before = semcache.score(lookups, 0.80)
    after = semcache.score(lookups, 0.80, agree)
    assert after.wrong <= 0.55 * before.wrong
    assert 0 < before.right - after.right <= 12


def test_score_counts_each_kind_of_lookup():
    cached = [semcache.Question(f"q{i}", i, "cached") for i in (1, 2)]

    def lookup(kind, group, match, similarity):
        question = semcache.Question("text", group, kind)
        return semcache.Lookup(question, cached[match - 1], similarity)

    lookups = [
        lookup("same", 1, 1, 0.9),  # right
        lookup("same", 2, 1, 0.9),  # a paraphrase sent to another question's answer
        lookup("same", 2, 2, 0.7),  # below the threshold
        lookup("number", 1, 1, 0.9),  # a look-alike
        lookup("unrelated", 0, 1, 0.3),
    ]
    s = semcache.score(lookups, 0.8)
    assert (s.right, s.wrong, s.missed) == (1, 2, 2)
    assert s.hit_rate == pytest.approx(1 / 3)
    assert s.wrong_share == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("cached", "asked"),
    [
        ("Roll back to revision 2", "Roll back to revision 3"),
        ("Can I ship to Spain?", "Can I not ship to Spain?"),
        ("How do I enable swap?", "How do I disable swap?"),
        ("What was inflation in Germany?", "What was inflation in France?"),
        ("The train from Munich to Berlin", "The train from Berlin to Munich"),
    ],
)
def test_the_detail_check_blocks_a_changed_detail(cached, asked):
    assert not agree(cached, asked)
    assert agree(cached, cached)


def test_what_the_detail_check_cannot_see():
    assert agree("How often are backups taken?", "How often are backups tested?")


def test_embeddings_are_tied_to_the_questions(monkeypatch):
    changed = semcache.load_questions()[:-1]
    monkeypatch.setattr(semcache, "load_questions", lambda: changed)
    with pytest.raises(ValueError, match=r"run embed\.py"):
        semcache.load_vectors()
