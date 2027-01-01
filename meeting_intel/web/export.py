"""Write the pre-analysed meetings shown on the page. Needs ffmpeg.

Uses cached transcripts, diarization and extraction results. Only the spoken
summary calls the OpenAI API, and only if its file does not exist yet.
"""

import argparse
import json
import subprocess
from pathlib import Path

from openai import OpenAI

from meeting_intel.diarization.sherpa_backend import (
    DEFAULT_EMBEDDING,
    DEFAULT_THRESHOLD,
)
from meeting_intel.extraction.schemas import MeetingRecord
from meeting_intel.schemas import Diarization, Transcript
from meeting_intel.speech.tts import spoken_script, synthesize
from meeting_intel.web.view import meeting_view

DATA = Path(__file__).parent / "static" / "data"
MEETINGS = ("IS1009c", "TS3003c", "ES2004b")


def export(meeting: str) -> dict[str, object]:
    stem = f"outputs/{meeting}.large-v3-turbo"
    setup = f"{DEFAULT_EMBEDDING}.threshold{DEFAULT_THRESHOLD}"
    transcript = Transcript.model_validate_json(Path(f"{stem}.json").read_text("utf-8"))
    diarization = Diarization.model_validate_json(
        Path(f"outputs/diarization/{meeting}.{setup}.json").read_text("utf-8")
    )
    saved = Path(f"results/extraction/gpt-5.5/{meeting}.large-v3-turbo.json")
    record = MeetingRecord.model_validate(
        json.loads(saved.read_text("utf-8"))["record"]
    )

    audio = DATA / f"{meeting}.mp3"
    if not audio.exists():
        source = f"data/audio/{meeting}.Mix-Headset.wav"
        command = ["ffmpeg", "-loglevel", "error", "-i", source]
        subprocess.run([*command, "-ac", "1", "-b:a", "24k", str(audio)], check=True)
    speech = DATA / f"{meeting}.summary.mp3"
    if not speech.exists():
        synthesize(spoken_script(record), speech, OpenAI())

    view = meeting_view(
        transcript.words, diarization.turns, record, transcript.audio_seconds
    )
    view |= {"id": meeting, "audio": audio.name, "speech": speech.name}
    (DATA / f"{meeting}.json").write_text(json.dumps(view) + "\n", "utf-8")
    return view


def main() -> None:
    parser = argparse.ArgumentParser(prog="meeting_intel.web.export")
    parser.add_argument("meetings", nargs="*", default=MEETINGS)
    args = parser.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    index = []
    for meeting in args.meetings:
        view = export(meeting)
        items: list[dict[str, object]] = [*view["decisions"], *view["actions"]]  # type: ignore[misc]
        located = sum(item["start"] is not None for item in items)
        print(f"{meeting}: {located}/{len(items)} items located in the audio")
        index.append(meeting)
    (DATA / "index.json").write_text(json.dumps(index) + "\n", "utf-8")


if __name__ == "__main__":
    main()
