"""Tune the clustering threshold on development meetings, then score on test meetings.

Choosing the threshold on the meetings that are reported would flatter the
result, so the two sets are disjoint. A second test row per model is told the
true number of speakers, which shows how much error comes from counting them.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from meeting_intel.ami import fetch_meeting, load_reference
from meeting_intel.diarization.sherpa_backend import EMBEDDING_MODELS, SherpaDiarizer
from meeting_intel.evaluation.benchmark import DEFAULT_MEETINGS as TEST_MEETINGS
from meeting_intel.evaluation.der import DerCounts, count_der, reference_turns
from meeting_intel.schemas import Diarization

# Same three recording sites as the test meetings, from the AMI development split.
DEV_MEETINGS = ("ES2011a", "IS1008a", "TS3004a")
THRESHOLDS = (0.5, 0.7, 0.9, 1.0, 1.1)
COLLARS = {"strict": 0.0, "collar": 0.5}
AMI_SPEAKERS = 4


def evaluate(
    embedding: str,
    meetings: tuple[str, ...],
    data_dir: Path,
    output_dir: Path,
    threshold: float = 0.7,
    num_speakers: int | None = None,
) -> dict[str, Any]:
    clusters = f"speakers{num_speakers}" if num_speakers else f"threshold{threshold}"
    name = f"{embedding}.{clusters}"
    diarizer: SherpaDiarizer | None = None
    totals = {key: DerCounts() for key in COLLARS}
    speakers_found = {}
    audio_seconds = processing_seconds = 0.0

    for meeting_id in meetings:
        audio_path = fetch_meeting(meeting_id, data_dir)
        output = output_dir / "diarization" / f"{meeting_id}.{name}.json"
        if output.exists():
            result = Diarization.model_validate_json(output.read_text(encoding="utf-8"))
        else:
            diarizer = diarizer or SherpaDiarizer(embedding, threshold, num_speakers)
            result = diarizer.diarize(audio_path, meeting_id)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(result.model_dump_json(indent=2), encoding="utf-8")

        reference = reference_turns(load_reference(meeting_id, data_dir))
        for key, collar in COLLARS.items():
            totals[key] += count_der(
                reference, result.turns, result.audio_seconds, collar
            )
        speakers_found[meeting_id] = len({turn.speaker for turn in result.turns})
        audio_seconds += result.audio_seconds
        processing_seconds += result.processing_seconds

    row = {
        "embedding": embedding,
        "threshold": None if num_speakers else threshold,
        "num_speakers": num_speakers,
        "der": {key: round(c.der, 4) for key, c in totals.items()},
        "parts_strict": {
            part: round(getattr(totals["strict"], part) / totals["strict"].total, 4)
            for part in ("missed", "false_alarm", "confusion")
        },
        "speakers_found": speakers_found,
        "real_time_factor": round(processing_seconds / audio_seconds, 3),
    }
    print(name, meetings[0], row["der"], speakers_found, flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(prog="diarization_benchmark", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--results", type=Path, default=Path("results/diarization.json")
    )
    args = parser.parse_args()

    report: dict[str, Any] = {
        "dev_meetings": DEV_MEETINGS,
        "test_meetings": TEST_MEETINGS,
        "dev": [],
        "test": [],
    }

    def save() -> None:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for embedding in EMBEDDING_MODELS:
        dev = [
            evaluate(
                embedding, DEV_MEETINGS, args.data_dir, args.output_dir, threshold=t
            )
            for t in THRESHOLDS
        ]
        report["dev"] += dev
        best = min(dev, key=lambda row: row["der"]["strict"])["threshold"]
        for speakers in (None, AMI_SPEAKERS):
            report["test"].append(
                evaluate(
                    embedding,
                    TEST_MEETINGS,
                    args.data_dir,
                    args.output_dir,
                    threshold=best,
                    num_speakers=speakers,
                )
            )
            save()


if __name__ == "__main__":
    main()
