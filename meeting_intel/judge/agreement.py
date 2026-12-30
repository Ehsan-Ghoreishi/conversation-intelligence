"""Agreement between the judge and the human rater.

Raw agreement is misleading when one answer dominates, so Cohen's kappa, which
subtracts the agreement expected by chance, is reported with it.
"""

import argparse
import json
from pathlib import Path


def cohen_kappa(first: list[bool], second: list[bool]) -> float | None:
    """Return None when chance agreement is total and kappa is undefined."""
    if len(first) != len(second) or not first:
        raise ValueError("Need two equally long, non-empty lists of labels")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    p, q = sum(first) / n, sum(second) / n
    expected = p * q + (1 - p) * (1 - q)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def compare(
    questions: list[dict[str, str]],
    judge: dict[str, dict[str, bool]],
    human: dict[str, dict[str, bool | None]],
) -> dict[str, dict[str, dict[str, float | None]]]:
    """Group by split and criterion; questions the human skipped are left out."""
    pairs: dict[tuple[str, str], list[tuple[bool, bool]]] = {}
    for question in questions:
        labels = human.get(question["id"], {})
        for criterion, label in labels.items():
            if label is None:  # the rater was unsure
                continue
            key = (question["split"], criterion)
            pairs.setdefault(key, []).append((judge[question["id"]][criterion], label))

    report: dict[str, dict[str, dict[str, float | None]]] = {}
    for (split, criterion), values in sorted(pairs.items()):
        judged, rated = [j for j, _ in values], [h for _, h in values]
        report.setdefault(split, {})[criterion] = {
            "n": len(values),
            "agreement": sum(j == h for j, h in values) / len(values),
            "kappa": cohen_kappa(judged, rated),
            "judge_yes_rate": sum(judged) / len(values),
            "human_yes_rate": sum(rated) / len(values),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="meeting_intel.judge.agreement", description=__doc__
    )
    parser.add_argument("--dir", type=Path, default=Path("results/calibration"))
    parser.add_argument("--judge", default="judge_v1.json")
    args = parser.parse_args()

    def load(name: str) -> dict[str, object]:
        return json.loads((args.dir / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    questions = json.loads((args.dir / "questions.json").read_text(encoding="utf-8"))
    verdicts = load(args.judge)["verdicts"]
    report = compare(questions, verdicts, load("human.json"))  # type: ignore[arg-type]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
