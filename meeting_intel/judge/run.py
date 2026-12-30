"""Let the judge answer every question of the rating set."""

import argparse
import json
from pathlib import Path

from openai import OpenAI

from meeting_intel.judge import rubric
from meeting_intel.judge.judge import DEFAULT_MODEL, judge_coverage, judge_item


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="meeting_intel.judge.run", description=__doc__
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--questions", type=Path, default=Path("results/calibration/questions.json")
    )
    args = parser.parse_args()

    client = OpenAI()
    verdicts = {}
    for question in json.loads(args.questions.read_text(encoding="utf-8")):
        if question["type"] == "item":
            path = (
                Path("outputs") / f"{question['meeting']}.large-v3-turbo.dialogue.txt"
            )
            verdict = judge_item(
                path.read_text(encoding="utf-8"),
                question["kind"],
                question["text"],
                client,
                args.model,
            ).model_dump()
        else:
            verdict = judge_coverage(
                question["text"],
                question["kind"],
                question["extracted"],
                client,
                args.model,
            ).model_dump()
        verdicts[question["id"]] = verdict

    report = {"model": args.model, "rubric": rubric.VERSION, "verdicts": verdicts}
    output = args.questions.with_name(f"judge_{rubric.VERSION}.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(verdicts)} verdicts -> {output}")


if __name__ == "__main__":
    main()
