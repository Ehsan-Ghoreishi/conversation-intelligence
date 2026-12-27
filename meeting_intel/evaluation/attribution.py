"""Score the selected diarization setup on the test meetings.

Reports how much of the diarization error comes from overlapped speech, and how
often a correctly recognised word is given to the right speaker.
"""

import json
from pathlib import Path

from meeting_intel.ami import load_reference
from meeting_intel.diarization.align import assign_speakers
from meeting_intel.diarization.sherpa_backend import (
    DEFAULT_EMBEDDING,
    DEFAULT_THRESHOLD,
)
from meeting_intel.evaluation.benchmark import DEFAULT_MEETINGS
from meeting_intel.evaluation.der import (
    DerCounts,
    count_der,
    reference_turns,
    speaker_attribution,
)
from meeting_intel.schemas import Diarization, Transcript

TRANSCRIPT_MODELS = ("large-v3-turbo", "parakeet-v2")


def main() -> None:
    setup = f"{DEFAULT_EMBEDDING}.threshold{DEFAULT_THRESHOLD}"
    totals = {False: DerCounts(), True: DerCounts()}
    words = {model: [0, 0] for model in TRANSCRIPT_MODELS}

    for meeting_id in DEFAULT_MEETINGS:
        path = Path("outputs/diarization") / f"{meeting_id}.{setup}.json"
        diarization = Diarization.model_validate_json(path.read_text(encoding="utf-8"))
        reference = load_reference(meeting_id, Path("data"))
        for skip in totals:
            totals[skip] += count_der(
                reference_turns(reference),
                diarization.turns,
                diarization.audio_seconds,
                skip_overlap=skip,
            )
        for model in TRANSCRIPT_MODELS:
            path = Path("outputs") / f"{meeting_id}.{model}.json"
            transcript = Transcript.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            labelled = assign_speakers(transcript.words, diarization.turns)
            correct, recognised = speaker_attribution(reference, labelled)
            words[model][0] += correct
            words[model][1] += recognised

    report = {
        "setup": setup,
        "der_all_speech": round(totals[False].der, 4),
        "der_without_overlap": round(totals[True].der, 4),
        "word_attribution_accuracy": {
            model: round(correct / recognised, 4)
            for model, (correct, recognised) in words.items()
        },
    }
    print(json.dumps(report, indent=2))
    Path("results/attribution.json").write_text(
        json.dumps(report, indent=2) + "\n", "utf-8"
    )


if __name__ == "__main__":
    main()
