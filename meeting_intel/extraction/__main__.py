"""Extract decisions and action items from a speaker-labelled transcript file."""

import argparse
import json
from pathlib import Path

from openai import OpenAI

from meeting_intel.extraction.extractor import DEFAULT_MODEL, extract
from meeting_intel.extraction.grounding import is_grounded
from meeting_intel.extraction.schemas import ActionItem, Decision


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="meeting_intel.extraction", description=__doc__
    )
    parser.add_argument("dialogues", nargs="+", type=Path, help="*.dialogue.txt files")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--results", type=Path, default=Path("results/extraction"))
    args = parser.parse_args()

    client = OpenAI()
    args.results.mkdir(parents=True, exist_ok=True)
    for path in args.dialogues:
        dialogue = path.read_text(encoding="utf-8")
        result = extract(dialogue, client, args.model)
        items: list[Decision | ActionItem] = [
            *result.record.decisions,
            *result.record.action_items,
        ]
        grounded = [is_grounded(item.evidence, dialogue) for item in items]

        name = path.name.removesuffix(".dialogue.txt")
        report = {
            "model": result.model,
            "seconds": round(result.seconds, 2),
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "grounded_items": sum(grounded),
            "total_items": len(items),
            "record": result.record.model_dump(),
        }
        output = args.results / f"{name}.json"
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"{name}: {len(result.record.decisions)} decisions, "
            f"{len(result.record.action_items)} action items, "
            f"{sum(grounded)}/{len(items)} grounded -> {output}"
        )


if __name__ == "__main__":
    main()
