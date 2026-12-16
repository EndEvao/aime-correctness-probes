import numpy as np
import pytest

from analyse.splits import inner_folds, level_balanced_group_folds


def pilot_like(n_per_level: int = 20, attempts: int = 8):
    pids, levels = [], []
    for lvl in range(1, 6):
        for i in range(n_per_level):
            pids += [f"L{lvl}_P{i}"] * attempts
            levels += [lvl] * attempts
    return np.array(pids), np.array(levels)


def test_every_attempt_tested_exactly_once_and_no_problem_crosses_folds():
    pids, levels = pilot_like()
    folds = level_balanced_group_folds(pids, levels, n_folds=5, seed=0)
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested) == list(range(len(pids)))
    for tr, te in folds:
        assert set(pids[tr]).isdisjoint(pids[te])
        assert len(tr) + len(te) == len(pids)


def test_balanced_by_level():
    pids, levels = pilot_like()
    for _, te in level_balanced_group_folds(pids, levels, n_folds=5, seed=0):
        problems = {p: l for p, l in zip(pids[te], levels[te])}
        counts = np.bincount(list(problems.values()), minlength=6)[1:]
        assert (counts == 4).all()  # 20 problems per level / 5 folds


def test_deterministic_and_seed_dependent():
    pids, levels = pilot_like()
    a = level_balanced_group_folds(pids, levels, 5, seed=0)
    b = level_balanced_group_folds(pids, levels, 5, seed=0)
    c = level_balanced_group_folds(pids, levels, 5, seed=1)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert not all(np.array_equal(x[1], y[1]) for x, y in zip(a, c))


def test_inner_folds_stay_inside_training_set():
    pids, levels = pilot_like()
    for tr, te in level_balanced_group_folds(pids, levels, 5, seed=0):
        for itr, iva in inner_folds(tr, pids, levels, 4, seed=1):
            assert set(itr) | set(iva) <= set(tr)
            assert set(pids[iva]).isdisjoint(pids[te])
            assert set(pids[itr]).isdisjoint(pids[iva])


def test_uneven_levels_never_leave_a_fold_empty():
    pids, levels = pilot_like(n_per_level=3)  # 3 per level, 4 folds: naive dealing empties fold 3
    folds = level_balanced_group_folds(pids, levels, n_folds=4, seed=0)
    sizes = [len(set(pids[te])) for _, te in folds]
    assert min(sizes) >= 3 and max(sizes) - min(sizes) <= 1


def test_problem_with_two_levels_is_rejected():
    with pytest.raises(ValueError):
        level_balanced_group_folds(np.array(["a", "a"]), np.array([1, 2]), 2, 0)
