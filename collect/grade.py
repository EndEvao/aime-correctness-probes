"""Deterministic answer grading (rule 3: no language model as grader).

Our own normaliser in the MATH / PRM800K style decides every label. math-verify runs alongside as a
cross-check only; every disagreement is listed in grade_report.json for checking by hand.

    python -m collect.grade --config configs/pilot.yaml

Reads  data/<run>/attempts.jsonl (needs problem_id, attempt_id, answer_text, reference_answer, hit_cap)
Writes data/<run>/labels.jsonl   (problem_id, attempt_id, extracted, correct, strict, mv_correct)
       data/<run>/grade_report.json
"""

from __future__ import annotations

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _boxed_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, contents) of every \boxed{...} / \fbox{...} (brace-matched) or `\boxed x`, in order."""
    spans = []
    for m in re.finditer(r"\\(?:boxed|fbox)", text):
        i, rest = m.start(), text[m.end():]
        if rest.lstrip().startswith("{"):
            j = m.end() + len(rest) - len(rest.lstrip())
            depth = 0
            for k in range(j, len(text)):
                depth += {"{": 1, "}": -1}.get(text[k], 0)
                if depth == 0:
                    spans.append((i, k + 1, text[j + 1 : k]))
                    break
        else:
            b = re.match(r" (\S+)", rest)  # "\boxed 5"
            if b and m.group() == "\\boxed":
                spans.append((i, m.end() + b.end(), b.group(1).rstrip("$.")))
    # A box that contains another box is not itself an answer; the inner box is (aime_v1:
    # "\boxed{29 + 96 = \boxed{125}}" -> "125"). Nested boxes are otherwise counted twice and
    # joined as one answer, "29 + 96 = \boxed{125}, 125".
    return [s for s in spans if not any(s[0] < t[0] and t[1] <= s[1] for t in spans)]


def last_boxed(text: str | None) -> str | None:
    """Contents of the last \boxed{...} or \fbox{...} (brace-matched), or of `\boxed x` without braces."""
    spans = _boxed_spans(text) if text else []
    return spans[-1][2] if spans else None


# What may sit between boxes that together form one answer: spaces, commas, $, LaTeX spacing, "and".
_BOX_SEPARATOR = re.compile(r"(?:[\s,$]|\\q?quad|\\[,;:! ]|\\text\s*\{\s*,?\s*(?:and)?\s*\}|and)*")


def final_boxed(text: str | None) -> str | None:
    """The final answer: the last box, joined with any boxes directly before it that are separated only by
    spaces, commas, $, LaTeX spacing or "and". "\boxed{-2}, \boxed{1}" -> "-2, 1" (one multi-value answer
    split across boxes). Any other text in between means the earlier box is not part of the final answer."""
    spans = _boxed_spans(text) if text else []
    if not spans:
        return None
    group = [spans[-1]]
    for prev in reversed(spans[:-1]):
        if not _BOX_SEPARATOR.fullmatch(text[prev[1] : group[0][0]]):
            break
        group.insert(0, prev)
    return ", ".join(c for _, _, c in group)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

_UNIT_WORDS = (
    "degrees?|cm|centimeters?|meters?|m|km|inches|inch|in|feet|foot|ft|units?|square units|sq units|"
    "dollars?|cents?|hours?|minutes?|seconds?|days?|weeks?|years?|mph|miles?|pounds?|ounces?|"
    "grams?|kg|liters?|students?|people|ways|points?"
)


def _text_contents(s: str) -> str:
    return re.sub(r"\\(?:text|textbf|mathrm|mbox|textnormal)\s*\{([^{}]*)\}", r"\1", s)


def _fix_fracs(s: str) -> str:
    """\\frac12 -> \\frac{1}{2}, \\frac1{2} -> \\frac{1}{2}, \\frac{1}2 -> \\frac{1}{2}."""
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*(\d)\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\s*(\{[^{}]*\})\s*(\d)", r"\\frac\1{\2}", s)
    return s


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt\s*(\d+|[a-zA-Z])", r"\\sqrt{\1}", s)


def normalise(s: str | None) -> str:
    """Canonical string form of an answer. Conservative: only rewrites that cannot change the value."""
    if s is None:
        return ""
    s = s.strip()
    s = s.replace("\n", "").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\\\", "\\")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\displaystyle", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = _text_contents(s)
    s = re.sub(rf"(?<=[0-9}}])\s*(?:{_UNIT_WORDS})\s*$", "", s)  # trailing unit after a number: "5 cm" -> "5"
    s = s.rstrip(".")
    s = s.replace(" ", "")
    s = re.sub(r"^[a-zA-Z]\s*=", "", s) if re.match(r"^[a-zA-Z]=", s) and "," not in s else s  # "x=5" -> "5"
    s = re.sub(r"^(\d+)_\{?\d+\}?$", r"\1", s)  # base subscript: "4210_{5}" -> "4210" (the problem names the base)
    s = _fix_fracs(_fix_sqrt(s))
    s = re.sub(r"(?<![\d])\.(\d)", r"0.\1", s)  # ".5" -> "0.5"
    s = re.sub(r"^(\d+)/(\d+)$", r"\\frac{\1}{\2}", s)  # "1/2" -> "\frac{1}{2}"
    s = re.sub(r"^-(\d+)/(\d+)$", r"-\\frac{\1}{\2}", s)
    if s.startswith("{") and s.endswith("}") and _balanced(s[1:-1]):
        s = s[1:-1]
    return s


def _balanced(s: str) -> bool:
    depth = 0
    for ch in s:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth < 0:
            return False
    return depth == 0


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

_NUM = re.compile(r"^-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$|^-?\.\d+$")
_FRAC = re.compile(r"^(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}$")


def to_number(s: str) -> Fraction | None:
    """Exact value of an integer, decimal (thousands commas allowed) or \\frac{a}{b}; else None."""
    if _NUM.match(s):
        return Fraction(s.replace(",", ""))
    m = _FRAC.match(s)
    if m and int(m.group(3)) != 0:
        value = Fraction(int(m.group(2)), int(m.group(3)))
        return -value if m.group(1) else value
    return None


def _split_top_level(s: str) -> tuple[str, list[str]] | None:
    """'(a,b)' -> ('()', ['a','b']) when wrapped in matching brackets with top-level commas."""
    if len(s) < 2 or s[0] not in "([{" or s[-1] not in ")]}":
        return None
    inner, parts, depth, cur = s[1:-1], [], 0, ""
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                return None
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return (s[0] + s[-1], parts) if len(parts) > 1 else None


def _equal_normalised(a: str, b: str) -> bool:
    if a == b:
        return True
    na, nb = to_number(a), to_number(b)
    if na is not None and nb is not None:
        return na == nb
    ta, tb = _split_top_level(a), _split_top_level(b)
    if ta and tb and ta[0] == tb[0] and len(ta[1]) == len(tb[1]):
        return all(_equal_normalised(x, y) for x, y in zip(ta[1], tb[1]))
    # unordered comma lists without brackets, e.g. solutions "1,-2" vs "-2,1"
    if "," in a and "," in b and not ta and not tb and not _NUM.match(a) and not _NUM.match(b):
        pa, pb = a.split(","), b.split(",")
        return len(pa) == len(pb) and all(any(_equal_normalised(x, y) for y in pb) for x in pa) \
            and all(any(_equal_normalised(y, x) for x in pa) for y in pb)
    return a.lower() == b.lower() and not any(c.isdigit() for c in a)  # text answers, case-insensitive


def is_equivalent(prediction: str | None, reference: str) -> bool:
    if prediction is None:
        return False
    return _equal_normalised(normalise(prediction), normalise(reference))


def is_strict(reference: str) -> bool:
    """claude.md strict subset: reference, after stripping $, spaces and \\text{}, is an integer, decimal or simple fraction."""
    s = _text_contents(reference).replace("$", "").replace(" ", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return bool(_NUM.match(s) or _FRAC.match(s) or re.match(r"^-?\d+/\d+$", s))


# ---------------------------------------------------------------------------
# Cross-check and CLI
# ---------------------------------------------------------------------------


def math_verify_correct(answer_text: str | None, reference: str) -> bool | None:
    """math-verify's verdict, or None if it errors. Cross-check only; never used as the label."""
    try:
        from math_verify import parse, verify

        if not answer_text:
            return False
        return bool(verify(parse(f"${reference}$"), parse(answer_text)))
    except Exception:
        return None


def grade_attempts(attempts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a in attempts.itertuples(index=False):
        if not isinstance(a.reference_answer, str):  # e.g. a reader that guessed "3" -> 3
            raise TypeError(f"reference answer for {a.problem_id} is {type(a.reference_answer).__name__}, not str")
        answer = None if a.hit_cap or not isinstance(a.answer_text, str) else a.answer_text
        extracted = final_boxed(answer)
        rows.append({
            "problem_id": a.problem_id,
            "attempt_id": a.attempt_id,
            "extracted": extracted,
            "correct": is_equivalent(extracted, a.reference_answer),
            "strict": is_strict(a.reference_answer),
            "mv_correct": math_verify_correct(answer, a.reference_answer),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    from common import REPO_ROOT, load_config, read_jsonl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    data_dir = args.root / "data" / load_config(args.config)["run_name"]

    attempts = read_jsonl(data_dir / "attempts.jsonl")
    labels = grade_attempts(attempts)
    labels.to_json(data_dir / "labels.jsonl", orient="records", lines=True, double_precision=15)

    merged = labels.merge(attempts[["problem_id", "attempt_id", "reference_answer", "hit_cap"]],
                          on=["problem_id", "attempt_id"])
    disagree = merged[merged["mv_correct"].notna() & (merged["mv_correct"] != merged["correct"])]
    report = {
        "n_attempts": len(labels),
        "accuracy": float(labels["correct"].mean()),
        "accuracy_strict": float(labels.loc[labels["strict"], "correct"].mean()) if labels["strict"].any() else None,
        "n_strict_problems": int(labels.loc[labels["strict"], "problem_id"].nunique()),
        "n_hit_cap": int(attempts["hit_cap"].sum()),
        "n_no_boxed_answer": int(labels["extracted"].isna().sum()),
        "n_math_verify_errors": int(labels["mv_correct"].isna().sum()),
        "n_disagreements": len(disagree),
        "disagreements": disagree[["problem_id", "attempt_id", "extracted", "reference_answer", "correct",
                                   "mv_correct"]].to_dict(orient="records"),
    }
    (data_dir / "grade_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}, indent=2))
    print(f"{len(disagree)} disagreements with math-verify -> check by hand in {data_dir / 'grade_report.json'}")


if __name__ == "__main__":
    main()
