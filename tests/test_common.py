import pandas as pd
import pytest

from common import problem_seed, select_problems


def fake_math500(n_per_level: int = 30) -> pd.DataFrame:
    rows = [{"unique_id": f"test/x/{lvl}_{i:03d}.json", "level": lvl} for lvl in range(1, 6) for i in range(n_per_level)]
    return pd.DataFrame(rows)


def test_select_problems_balanced_and_unique():
    ids = select_problems(fake_math500(), per_level=20, seed=0)
    assert len(ids) == len(set(ids)) == 100
    levels = pd.Series([int(i.split("/")[-1].split("_")[0]) for i in ids]).value_counts()
    assert (levels == 20).all()


def test_select_problems_reproducible_and_order_independent():
    df = fake_math500()
    shuffled = df.sample(frac=1, random_state=123)
    assert select_problems(df, 20, seed=0) == select_problems(shuffled, 20, seed=0)
    assert select_problems(df, 20, seed=0) != select_problems(df, 20, seed=1)


def test_problem_seed_stable_and_distinct():
    assert problem_seed(0, "test/algebra/1.json") == problem_seed(0, "test/algebra/1.json")
    assert problem_seed(0, "test/algebra/1.json") != problem_seed(0, "test/algebra/2.json")
    assert problem_seed(0, "test/algebra/1.json") != problem_seed(1, "test/algebra/1.json")
    assert 0 <= problem_seed(0, "x") < 2**31


# --- multiple problem sources ---------------------------------------------------

def _fake_sources(monkeypatch):
    import common

    def make(name, answers, levels):
        return lambda: pd.DataFrame({"unique_id": [f"{name}/{i}" for i in range(len(answers))], "problem": "p",
                                     "answer": answers, "level": levels, "subject": "s", "source": name})
    monkeypatch.setattr(common, "SOURCES", {
        "a": make("a", ["116", "x^2", "7", "\\frac{1}{2}"], [None] * 4),
        "b": make("b", ["3", "4", "5", "(1,2)"], [6.0, 7.0, 7.5, 9.0]),
    })


def test_load_problems_filters_strict_and_min_level(monkeypatch):
    from common import PROBLEM_COLUMNS, load_problems

    _fake_sources(monkeypatch)
    df = load_problems({"sources": [{"name": "a"}, {"name": "b", "min_level": 7}], "strict_only": True})
    assert list(df.columns) == PROBLEM_COLUMNS
    assert df["unique_id"].tolist() == ["a/0", "a/2", "a/3", "b/1", "b/2"]  # x^2, level 6 and (1,2) dropped


def test_select_per_source_is_reproducible_and_balanced(monkeypatch):
    from common import load_problems, select_per_source

    _fake_sources(monkeypatch)
    df = load_problems({"sources": [{"name": "a"}, {"name": "b"}]})
    picked = select_per_source(df, 2, seed=0)
    assert picked == select_per_source(df.sample(frac=1, random_state=1), 2, seed=0)  # row order irrelevant
    assert [p.split("/")[0] for p in picked] == ["a", "a", "b", "b"]
    with pytest.raises(ValueError, match="only 4 eligible"):
        select_per_source(df, 5, seed=0)


@pytest.mark.parametrize("level, expected", [(3, 3), (3.0, 3), (7.5, 7.5), (None, None), (float("nan"), None)])
def test_clean_level(level, expected):
    from collect.generate import clean_level

    assert clean_level(level) == expected and type(clean_level(level)) is type(expected)
