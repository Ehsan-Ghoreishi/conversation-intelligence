"""Score one set of extraction results with the judge.

Precision is the share of extracted items judged both supported and of the right
type. Coverage is the share of human reference items that were extracted.
"""

import argparse
import json
from pathlib import Path

from openai import OpenAI

from meeting_intel.ami_summaries import load_reference_items
from meeting_intel.evaluation.benchmark import DEFAULT_MEETINGS as TEST_MEETINGS
from meeting_intel.evaluation.diarization_benchmark import DEV_MEETINGS
from meeting_intel.judge import rubric
from meeting_intel.judge.judge import DEFAULT_MODEL, Kind, judge_coverage, judge_item

SPLITS = {"dev": DEV_MEETINGS, "test": TEST_MEETINGS}
KINDS: tuple[tuple[Kind, str, str, str], ...] = (
    ("decision", "decisions", "decision", "decisions"),
    ("action item", "action_items", "task", "actions"),
)


def score(results: Path, split: str, client: OpenAI, model: str) -> dict[str, object]:
    good = items = covered = references = 0
    for meeting in SPLITS[split]:
        name = f"{meeting}.large-v3-turbo"
        dialogue = (Path("outputs") / f"{name}.dialogue.txt").read_text(
            encoding="utf-8"
        )
        record = json.loads((results / f"{name}.json").read_text(encoding="utf-8"))[
            "record"
        ]
        reference = load_reference_items(meeting, Path("data"))
        for kind, key, field, reference_field in KINDS:
            extracted = [entry[field] for entry in record[key]]
            for text in extracted:
                verdict = judge_item(dialogue, kind, text, client, model)
                good += verdict.supported and verdict.correct_type
                items += 1
            for text in getattr(reference, reference_field):
                covered += judge_coverage(text, kind, extracted, client, model).covered
                references += 1
    return {
        "results": results.as_posix(),
        "split": split,
        "judge": model,
        "rubric": rubric.VERSION,
        "items": items,
        "good_items": good,
        "precision": round(good / items, 3) if items else None,
        "reference_items": references,
        "covered_items": covered,
        "coverage": round(covered / references, 3) if references else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="meeting_intel.judge.score", description=__doc__
    )
    parser.add_argument("results", type=Path, help="folder with extraction JSON files")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    report = score(args.results, args.split, OpenAI(), args.model)
    output = (
        Path("results/scores")
        / f"{args.results.parent.name}.{args.results.name}.{args.split}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
