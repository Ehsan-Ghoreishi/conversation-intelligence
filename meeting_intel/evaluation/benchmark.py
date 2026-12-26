"""Score every speech-to-text model on the same meetings.

WER is pooled: total errors divided by total reference words, so a long meeting
weighs more than a short one. Models run one after another to keep timings clean.
"""

import argparse
import functools
import json
import os
import platform
from pathlib import Path
from typing import Any

from meeting_intel.ami import fetch_meeting, load_reference
from meeting_intel.evaluation.wer import NORMALIZERS, ErrorCounts, count_errors
from meeting_intel.pipeline import cached_transcript
from meeting_intel.stt.base import Transcriber
from meeting_intel.stt.registry import MODELS, build_transcriber

# One meeting from each of three recording sites in the AMI test split.
DEFAULT_MEETINGS = ("ES2004a", "IS1009a", "TS3003a")


def benchmark_model(
    model: str, meetings: list[str], data_dir: Path, output_dir: Path
) -> dict[str, Any]:
    build = functools.cache(build_transcriber)

    def make() -> Transcriber:
        return build(model)

    totals = {name: ErrorCounts() for name in NORMALIZERS}
    per_meeting = {}
    audio_seconds = processing_seconds = 0.0

    for meeting_id in meetings:
        audio_path = fetch_meeting(meeting_id, data_dir)
        reference = " ".join(word.text for word in load_reference(meeting_id, data_dir))
        output = output_dir / f"{meeting_id}.{model}.json"
        transcript = cached_transcript(output, make, audio_path, meeting_id)

        counts = {
            name: count_errors(reference, transcript.text, name) for name in NORMALIZERS
        }
        totals = {name: totals[name] + counts[name] for name in NORMALIZERS}
        audio_seconds += transcript.audio_seconds
        processing_seconds += transcript.processing_seconds
        per_meeting[meeting_id] = {name: round(c.wer, 4) for name, c in counts.items()}
        print(f"{model} {meeting_id} {per_meeting[meeting_id]}", flush=True)

    return {
        "model": model,
        "wer": {name: round(c.wer, 4) for name, c in totals.items()},
        "errors": {name: vars(c) for name, c in totals.items()},
        "real_time_factor": round(processing_seconds / audio_seconds, 3),
        "audio_seconds": round(audio_seconds, 1),
        "per_meeting": per_meeting,
    }


def markdown_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | WER basic | WER standard | Sub | Del | Ins | RTF |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: r["wer"]["standard"]):
        errors = row["errors"]["standard"]
        rates = [
            errors[kind] / errors["reference_words"]
            for kind in ("substitutions", "deletions", "insertions")
        ]
        lines.append(
            f"| {row['model']} | {row['wer']['basic']:.3f} | {row['wer']['standard']:.3f} | "
            + " | ".join(f"{rate:.3f}" for rate in rates)
            + f" | {row['real_time_factor']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="benchmark", description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--meetings", nargs="+", default=list(DEFAULT_MEETINGS))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--results", type=Path, default=Path("results/stt_benchmark.json")
    )
    args = parser.parse_args()

    args.results.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for model in args.models:
        rows.append(
            benchmark_model(model, args.meetings, args.data_dir, args.output_dir)
        )
        report = {
            "meetings": args.meetings,
            "device": "cpu",
            "cpu_count": os.cpu_count(),
            "machine": platform.machine(),
            "models": rows,
        }
        # Written after every model, so a failure late in a long run loses nothing.
        args.results.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(markdown_table(rows))


if __name__ == "__main__":
    main()
