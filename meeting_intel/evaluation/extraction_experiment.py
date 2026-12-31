"""Compare extraction strategies on the development meetings only."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from meeting_intel.extraction.chunked import extract_in_parts
from meeting_intel.extraction.extractor import DEFAULT_MODEL, INSTRUCTIONS, extract
from meeting_intel.extraction.schemas import MeetingRecord
from meeting_intel.judge.judge import DEFAULT_MODEL as JUDGE_MODEL
from meeting_intel.judge.score import score
from meeting_intel.prepare import DEV, TRANSCRIBER

INCLUSIVE = (
    INSTRUCTIONS
    + """

Read the whole meeting before answering. Choices about the product or the work
count as decisions when the group goes along with them, even without a vote.
Tasks handed to a role near the end of the meeting are action items; report each
person's task separately."""
)

Strategy = Callable[[str, OpenAI], MeetingRecord]
STRATEGIES: dict[str, Strategy] = {
    "one_pass": lambda text, client: extract(text, client).record,
    "one_pass_inclusive": lambda text, client: (
        extract(text, client, DEFAULT_MODEL, INCLUSIVE).record
    ),
    "parts": lambda text, client: extract_in_parts(text, client),
    "parts_inclusive": lambda text, client: extract_in_parts(
        text, client, instructions=INCLUSIVE
    ),
}


def run(name: str, client: OpenAI) -> dict[str, object]:
    folder = Path("results/experiments") / name
    folder.mkdir(parents=True, exist_ok=True)
    for meeting in DEV:
        stem = f"{meeting}.{TRANSCRIBER}"
        output = folder / f"{stem}.json"
        if output.exists():
            continue
        saved = Path("results/extraction") / DEFAULT_MODEL / f"{stem}.json"
        if name == "one_pass" and saved.exists():
            output.write_text(saved.read_text("utf-8"), "utf-8")
            continue
        dialogue = (Path("outputs") / f"{stem}.dialogue.txt").read_text("utf-8")
        record = STRATEGIES[name](dialogue, client)
        output.write_text(
            json.dumps({"record": record.model_dump()}, indent=2) + "\n", "utf-8"
        )
    report = score(folder, "dev", client, JUDGE_MODEL)
    print(json.dumps(report), flush=True)
    return report


def main() -> None:
    client = OpenAI(max_retries=6)
    with ThreadPoolExecutor(len(STRATEGIES)) as pool:
        reports = list(pool.map(lambda name: run(name, client), STRATEGIES))
    output = Path("results/experiments/dev_scores.json")
    output.write_text(json.dumps(reports, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
