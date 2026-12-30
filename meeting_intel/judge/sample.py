"""Build the blind rating set.

The rater sees items in random order without the model that produced them or the
judge's verdict. Development meetings are used to refine the rubric; test
meetings are held out to report agreement.
"""

import json
import random
from pathlib import Path
from typing import Any

from meeting_intel.ami_summaries import load_reference_items
from meeting_intel.evaluation.benchmark import DEFAULT_MEETINGS as TEST_MEETINGS
from meeting_intel.evaluation.diarization_benchmark import DEV_MEETINGS

EXTRACTORS = ("gpt-4o-mini", "gpt-5.4-mini")
TRANSCRIBER = "large-v3-turbo"
COVERAGE_QUESTIONS = 20
SEED = 7


def build(results_dir: Path, data_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    coverage: list[dict[str, Any]] = []
    for split, meetings in (("dev", DEV_MEETINGS), ("test", TEST_MEETINGS)):
        for meeting in meetings:
            reference = load_reference_items(meeting, data_dir)
            for model in EXTRACTORS:
                path = results_dir / model / f"{meeting}.{TRANSCRIBER}.json"
                record = json.loads(path.read_text(encoding="utf-8"))["record"]
                shared = {"split": split, "meeting": meeting, "model": model}
                decisions = [d["decision"] for d in record["decisions"]]
                actions = [a["task"] for a in record["action_items"]]
                for kind, key, field in (
                    ("decision", "decisions", "decision"),
                    ("action item", "action_items", "task"),
                ):
                    for entry in record[key]:
                        items.append(
                            shared
                            | {
                                "type": "item",
                                "kind": kind,
                                "text": entry[field],
                                "evidence": entry["evidence"],
                            }
                        )
                for kind, wanted, extracted in (
                    ("decision", reference.decisions, decisions),
                    ("action item", reference.actions, actions),
                ):
                    for text in wanted:
                        coverage.append(
                            shared
                            | {
                                "type": "coverage",
                                "kind": kind,
                                "text": text,
                                "extracted": extracted,
                            }
                        )

    generator = random.Random(SEED)
    questions = items + generator.sample(
        coverage, min(COVERAGE_QUESTIONS, len(coverage))
    )
    generator.shuffle(questions)
    return [{"id": f"q{number:02d}"} | q for number, q in enumerate(questions, start=1)]


def main() -> None:
    questions = build(Path("results/extraction"), Path("data"))
    output = Path("results/calibration/questions.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(questions, indent=2) + "\n", encoding="utf-8")
    print(f"{len(questions)} questions -> {output}")


if __name__ == "__main__":
    main()
