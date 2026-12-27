"""Command line entry point: transcribe one AMI meeting and score it."""

import argparse
from pathlib import Path

from meeting_intel.ami import fetch_meeting, load_reference
from meeting_intel.diarization.align import as_dialogue, assign_speakers
from meeting_intel.diarization.sherpa_backend import SherpaDiarizer
from meeting_intel.evaluation.wer import word_error_rate
from meeting_intel.stt.registry import MODELS, build_transcriber


def main() -> None:
    parser = argparse.ArgumentParser(prog="meeting_intel", description=__doc__)
    parser.add_argument("meeting_id", help="AMI meeting id, e.g. ES2004a")
    parser.add_argument("--model", default="base.en", choices=MODELS)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--speakers", action="store_true", help="also label who said what (diarization)"
    )
    args = parser.parse_args()

    audio_path = fetch_meeting(args.meeting_id, args.data_dir)
    reference = load_reference(args.meeting_id, args.data_dir)
    transcript = build_transcriber(args.model).transcribe(audio_path, args.meeting_id)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.meeting_id}.{args.model}.json"
    output.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

    wer = word_error_rate(" ".join(word.text for word in reference), transcript.text)
    print(f"model: {transcript.model}")
    print(
        f"audio: {transcript.audio_seconds:.0f}s  RTF: {transcript.real_time_factor:.2f}"
    )
    print(f"WER:   {wer:.3f}")
    print(f"saved: {output}")

    if args.speakers:
        turns = SherpaDiarizer().diarize(audio_path, args.meeting_id).turns
        dialogue = args.output_dir / f"{args.meeting_id}.{args.model}.dialogue.txt"
        dialogue.write_text(
            as_dialogue(assign_speakers(transcript.words, turns)) + "\n", "utf-8"
        )
        print(f"saved: {dialogue}")


if __name__ == "__main__":
    main()
