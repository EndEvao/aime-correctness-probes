"""Extract a compact label and answer-boundary audit from a locally collected run."""

import argparse
import csv
import json
from pathlib import Path

from collect.grade import final_boxed, is_equivalent


def export(data_dir: Path, output: Path) -> None:
    labels = {}
    with (data_dir / "labels.jsonl").open() as source:
        for line in source:
            label = json.loads(line)
            labels[label["problem_id"], label["attempt_id"]] = label
    fields = ["problem_id", "attempt_id", "correct", "hit_cap", "has_pre_answer",
              "earlier_box_marker", "earlier_box_matches_final"]
    with (data_dir / "attempts.jsonl").open() as source, output.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        for line in source:
            attempt = json.loads(line)
            label = labels.pop((attempt["problem_id"], attempt["attempt_id"]))
            prefix = attempt["text_pre_answer"]
            marker = r"\boxed" in (prefix or "")
            answer = label["extracted"]
            matches = marker and answer is not None and is_equivalent(final_boxed(prefix), answer)
            writer.writerow(dict(problem_id=attempt["problem_id"], attempt_id=attempt["attempt_id"],
                                 correct=label["correct"], hit_cap=attempt["hit_cap"],
                                 has_pre_answer=prefix is not None, earlier_box_marker=marker,
                                 earlier_box_matches_final=matches))
    if labels:
        raise ValueError("Some labels lack corresponding attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.data_dir, args.output)
