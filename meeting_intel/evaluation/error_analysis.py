"""Why are human reference items missed? Run on development meetings only.

Each reference item falls into one class:

found         extracted from the automatic transcript
transcription extracted only from the human transcript with true speakers
model         stated in the meeting, but not extracted even from the human transcript
unstated      the judge finds no support for it in the human transcript
"""

import json
from collections import Counter
from pathlib import Path

from openai import OpenAI

from meeting_intel.ami import load_reference
from meeting_intel.ami_summaries import load_reference_items
from meeting_intel.diarization.align import as_dialogue
from meeting_intel.extraction.extractor import DEFAULT_MODEL, extract
from meeting_intel.judge.judge import DEFAULT_MODEL as JUDGE_MODEL
from meeting_intel.judge.judge import Kind, judge_coverage, judge_item
from meeting_intel.prepare import DEV, TRANSCRIBER

FIELDS: tuple[tuple[Kind, str, str, str], ...] = (
    ("decision", "decisions", "decision", "decisions"),
    ("action item", "action_items", "task", "actions"),
)


def cached_record(
    path: Path, dialogue: str, client: OpenAI
) -> dict[str, list[dict[str, str]]]:
    if not path.exists():
        record = extract(dialogue, client, DEFAULT_MODEL).record
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"record": record.model_dump()}, indent=2), "utf-8")
    return json.loads(path.read_text("utf-8"))["record"]  # type: ignore[no-any-return]


def main() -> None:
    client = OpenAI()
    rows = []
    for meeting in DEV:
        name = f"{meeting}.{TRANSCRIBER}"
        path = Path("outputs") / f"{name}.dialogue.txt"
        if not path.exists():
            print(f"skipped, not prepared: {meeting}", flush=True)
            continue
        automatic = path.read_text("utf-8")
        human = as_dialogue(load_reference(meeting, Path("data")))
        records = {
            "automatic": cached_record(
                Path("results/extraction") / DEFAULT_MODEL / f"{name}.json",
                automatic,
                client,
            ),
            "human": cached_record(
                Path("results/extraction_from_reference") / f"{meeting}.json",
                human,
                client,
            ),
        }
        reference = load_reference_items(meeting, Path("data"))
        for kind, key, field, reference_field in FIELDS:
            for text in getattr(reference, reference_field):
                found = {
                    source: [entry[field] for entry in record[key]]
                    for source, record in records.items()
                }
                if judge_coverage(text, kind, found["automatic"], client).covered:
                    cause = "found"
                elif judge_coverage(text, kind, found["human"], client).covered:
                    cause = "transcription"
                elif judge_item(human, kind, text, client, JUDGE_MODEL).supported:
                    cause = "model"
                else:
                    cause = "unstated"
                rows.append(
                    {"meeting": meeting, "kind": kind, "text": text, "cause": cause}
                )
        print(meeting, Counter(row["cause"] for row in rows), flush=True)

    totals = Counter(row["cause"] for row in rows)
    output = Path("results/error_analysis_dev.json")
    output.write_text(
        json.dumps(
            {
                "meetings": sorted({r["meeting"] for r in rows}),
                "totals": totals,
                "items": rows,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )
    print(totals)


if __name__ == "__main__":
    main()
