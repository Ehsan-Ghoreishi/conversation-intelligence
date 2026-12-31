"""Build speaker-labelled transcripts for many meetings, resuming where it stopped."""

import argparse
import functools
from pathlib import Path

from meeting_intel.ami import fetch_meeting
from meeting_intel.diarization.align import as_dialogue, assign_speakers
from meeting_intel.diarization.sherpa_backend import (
    DEFAULT_EMBEDDING,
    DEFAULT_THRESHOLD,
    SherpaDiarizer,
)
from meeting_intel.pipeline import cached_transcript
from meeting_intel.schemas import Diarization
from meeting_intel.stt.registry import build_transcriber

TRANSCRIBER = "large-v3-turbo"
# Scenario meetings of the AMI split: four sessions (a-d) of each project team.
DEV = tuple(f"{team}{s}" for team in ("ES2011", "IS1008", "TS3004") for s in "abcd")
TEST = tuple(f"{team}{s}" for team in ("ES2004", "IS1009", "TS3003") for s in "abcd")


def main() -> None:
    parser = argparse.ArgumentParser(prog="meeting_intel.prepare", description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    args = parser.parse_args()

    transcriber = functools.cache(lambda: build_transcriber(TRANSCRIBER))
    diarizer = functools.cache(SherpaDiarizer)
    data, outputs = Path("data"), Path("outputs")

    for meeting in DEV if args.split == "dev" else TEST:
        dialogue = outputs / f"{meeting}.{TRANSCRIBER}.dialogue.txt"
        if dialogue.exists():
            continue
        audio = fetch_meeting(meeting, data)
        transcript = cached_transcript(
            outputs / f"{meeting}.{TRANSCRIBER}.json", transcriber, audio, meeting
        )
        setup = f"{DEFAULT_EMBEDDING}.threshold{DEFAULT_THRESHOLD}"
        saved = outputs / "diarization" / f"{meeting}.{setup}.json"
        if saved.exists():
            diarization = Diarization.model_validate_json(saved.read_text("utf-8"))
        else:
            diarization = diarizer().diarize(audio, meeting)
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text(diarization.model_dump_json(indent=2), "utf-8")
        words = assign_speakers(transcript.words, diarization.turns)
        dialogue.write_text(as_dialogue(words) + "\n", "utf-8")
        print(f"ready: {meeting}", flush=True)


if __name__ == "__main__":
    main()
