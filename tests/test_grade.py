"""Grader tests. Errors here invalidate every label downstream, so cases are explicit and by hand."""

import pandas as pd
import pytest

from collect.grade import final_boxed, grade_attempts, is_equivalent, is_strict, last_boxed, normalise, to_number


# --- extraction --------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    (r"so the answer is \boxed{5}.", "5"),
    (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
    (r"first \boxed{1} then \boxed{(3, \frac{\pi}{2})}", r"(3, \frac{\pi}{2})"),  # last one wins
    (r"\boxed{\left( 3, \frac{\pi}{2} \right)}", r"\left( 3, \frac{\pi}{2} \right)"),
    (r"\fbox{7}", "7"),
    (r"\boxed 5.", "5"),
    ("no box here", None),
    (r"\boxed{unclosed", None),
    (None, None),
])
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


@pytest.mark.parametrize("text, expected", [
    (r"\boxed{5}", "5"),
    ("$$\n\\boxed{-2}, \\boxed{1}\n$$", "-2, 1"),                      # pilot_v1, intermediate_algebra/1102
    (r"$\boxed{-2}$, $\boxed{1}$", "-2, 1"),
    (r"\boxed{-2}, \boxed{1} ... or in one box: \boxed{-2, 1}", "-2, 1"),  # text between: last box only
    (r"we found \boxed{3} earlier. Final answer: \boxed{4}", "4"),     # earlier box in prose: not joined
    (r"\boxed{-2} \quad \text{and} \quad \boxed{1}.", "-2, 1"),          # pilot_v1, 1102 attempts 1 and 5
    (r"\boxed{-2} and \boxed{1}", "-2, 1"),
    (r"\boxed{2} or \boxed{3}", "3"),                                 # other words: not joined
    (r"\boxed 5.", "5"),
    (r"\boxed{29 + 96 = \boxed{125}}", "125"),                       # aime_v1, 2022-II-2 attempt 7
    ("$$\n\\boxed{18 + 15 = \\boxed{33}}\n$$", "33"),                # aime_v1, 2023-II-9 attempt 2
    (r"\boxed{\boxed{5}}", "5"),
    (r"we had \boxed{3}. So \boxed{p + q = \boxed{7}}", "7"),             # earlier box in prose: not joined
    (None, None),
])
def test_final_boxed(text, expected):
    assert final_boxed(text) == expected


def test_split_boxes_grade_correct():
    attempts = pd.DataFrame([{"problem_id": "p", "attempt_id": 0, "answer_text": r"\boxed{-2}, \boxed{1}",
                              "reference_answer": "-2,1", "hit_cap": False}])
    assert grade_attempts(attempts)["correct"].tolist() == [True]


# --- equivalence: must be equal ---------------------------------------------

@pytest.mark.parametrize("pred, ref", [
    (r"(3, \frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)"),   # first real trace (problem 1)
    (r"\dfrac{1}{2}", r"\frac{1}{2}"),
    (r"\tfrac12", r"\frac{1}{2}"),
    ("0.5", r"\frac{1}{2}"),
    (".5", "0.5"),
    ("1/2", r"\frac{1}{2}"),
    ("-3/4", r"-\frac{3}{4}"),
    ("10,000", "10000"),
    ("5", "5.0"),
    (r"90^\circ", "90"),
    (r"90^{\circ}", "90"),
    (r"5\text{ cm}", "5"),
    ("4210", "4210_{5}"),            # pilot_v1, number_theory/847: "Express 555_10 in base 5"
    ("4210_5", "4210_{5}"),
    ("52_8", "52_{8}"),
    ("12 inches", "12"),
    (r"\$18.90", "18.90"),
    (r"25\%", "25"),
    ("x=4", "4"),
    (r"\sqrt3", r"\sqrt{3}"),
    (r"2\sqrt{2}", r"2\sqrt{2}"),
    (r"\text{Evelyn}", "Evelyn"),
    (r"\text{(C)}", "(C)"),
    ("1, -2", "-2, 1"),                                            # unordered solution list
    (r"[-2, 7]", r"[-2,7]"),
    (r"\{1,2\}", r"\{1,2\}"),
])
def test_equivalent(pred, ref):
    assert is_equivalent(pred, ref)


# --- equivalence: must NOT be equal -----------------------------------------

@pytest.mark.parametrize("pred, ref", [
    ("11", "10"),
    (r"\frac{1}{3}", "0.33"),           # exact comparison, no rounding
    (r"(3, \pi)", r"(3, \frac{\pi}{2})"),
    ("(1, 2)", "[1, 2]"),               # open vs closed interval
    ("(2, 1)", "(1, 2)"),               # ordered pair order matters
    ("1,000", "1"),
    ("-5", "5"),
    (r"\sqrt{2}", "2"),
    (None, "5"),
    ("", "5"),
    ("x", "y"),
    ("4211", "4210_{5}"),
    ("x_1", "x_2"),                     # subscripts on letters are not bases
])
def test_not_equivalent(pred, ref):
    assert not is_equivalent(pred, ref)


def test_normalise_is_idempotent():
    for s in [r"\left( 3, \dfrac{\pi}{2} \right)", r"5\text{ cm}", r"\frac12", "0.5", r"90^\circ"]:
        assert normalise(normalise(s)) == normalise(s)


def test_to_number():
    assert to_number("10,000") == 10000
    assert to_number(r"-\frac{3}{4}") == to_number("-0.75")
    assert to_number(r"\frac{1}{0}") is None
    assert to_number("x") is None


# --- strict subset ----------------------------------------------------------

@pytest.mark.parametrize("ref, strict", [
    ("5", True), ("-3", True), ("0.5", True), (r"\frac{7}{2}", True), (r"\dfrac{7}{2}", True),
    (r"-\frac{1}{4}", True), ("10,000", True), (r"\text{5}", True), ("$12$", True), ("3/4", True),
    (r"\left( 3, \frac{\pi}{2} \right)", False), (r"2\sqrt{2}", False), (r"\frac{\pi}{2}", False),
    ("[-2, 7]", False), (r"\text{Evelyn}", False), ("x^2+1", False), (r"90^\circ", False),
])
def test_is_strict(ref, strict):
    assert is_strict(ref) is strict


# --- whole attempts -----------------------------------------------------------

def test_grade_attempts():
    attempts = pd.DataFrame([
        {"problem_id": "p", "attempt_id": 0, "answer_text": r"... \boxed{(3, \frac{\pi}{2})}",
         "reference_answer": r"\left( 3, \frac{\pi}{2} \right)", "hit_cap": False},
        {"problem_id": "p", "attempt_id": 1, "answer_text": r"\boxed{(3, \pi)}",
         "reference_answer": r"\left( 3, \frac{\pi}{2} \right)", "hit_cap": False},
        {"problem_id": "q", "attempt_id": 0, "answer_text": "", "reference_answer": "5", "hit_cap": True},
        {"problem_id": "q", "attempt_id": 1, "answer_text": "I think it is 5.", "reference_answer": "5",
         "hit_cap": False},  # no \boxed -> incorrect
    ])
    labels = grade_attempts(attempts)
    assert labels["correct"].tolist() == [True, False, False, False]
    assert labels["strict"].tolist() == [False, False, True, True]
    assert labels.loc[0, "mv_correct"] is True or labels.loc[0, "mv_correct"] == True  # noqa: E712
