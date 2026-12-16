"""Grouped, level-balanced cross-validation folds (rule 1: split by problem, never by attempt)."""

from __future__ import annotations

import numpy as np


def level_balanced_group_folds(
    problem_ids: np.ndarray, levels: np.ndarray, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train_idx, test_idx) pairs over attempts. All attempts of a problem land in the same fold.

    Within each difficulty level, problems are shuffled (seeded) and dealt round-robin to folds,
    so every fold gets the same number of problems per level (±1 when a level does not divide evenly).
    Each level continues dealing where the previous level stopped, so uneven remainders spread across
    folds instead of piling onto the first ones (fold sizes differ by at most one problem).
    """
    problem_ids = np.asarray(problem_ids)
    levels = np.asarray(levels)
    problems = {}
    for pid, lvl in zip(problem_ids, levels):
        if problems.setdefault(pid, lvl) != lvl:
            raise ValueError(f"problem {pid} has more than one level")

    rng = np.random.default_rng(seed)
    if len(problems) < n_folds:
        raise ValueError(f"{len(problems)} problems cannot fill {n_folds} folds")
    fold_of, dealt = {}, 0
    for lvl in sorted(set(problems.values())):
        pids = np.array(sorted(p for p, l in problems.items() if l == lvl))
        for pid in rng.permutation(pids):
            fold_of[pid] = dealt % n_folds
            dealt += 1

    fold = np.array([fold_of[p] for p in problem_ids])
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(n_folds)]


def inner_folds(
    train_idx: np.ndarray, problem_ids: np.ndarray, levels: np.ndarray, n_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped, level-balanced folds inside a training set, as indices into the full attempt arrays.
    Used only to choose hyperparameters; the outer test fold is never touched."""
    sub = level_balanced_group_folds(problem_ids[train_idx], levels[train_idx], n_folds, seed)
    return [(train_idx[tr], train_idx[va]) for tr, va in sub]
