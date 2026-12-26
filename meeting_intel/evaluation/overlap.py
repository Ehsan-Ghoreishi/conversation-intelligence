"""How much worse is recognition where people talk at the same time?

A reference word counts as overlapped if another speaker is saying a word during
it. For each group the miss rate is the share of reference words that were
substituted or deleted. Insertions cannot be assigned to a group.
"""

import json
from pathlib import Path

import jiwer

from meeting_intel.ami import load_reference
from meeting_intel.evaluation.wer import normalize
from meeting_intel.schemas import Transcript, Word


def overlapped_flags(words: list[Word]) -> list[bool]:
    order = sorted(range(len(words)), key=lambda i: words[i].start)
    flags = [False] * len(words)
    for position, i in enumerate(order):
        for j in order[position + 1 :]:
            if words[j].start >= words[i].end:
                break
            if words[i].speaker != words[j].speaker:
                flags[i] = flags[j] = True
    return flags


def miss_counts(reference: list[Word], hypothesis: str) -> dict[bool, tuple[int, int]]:
    """Return {overlapped: (missed words, total words)}."""
    tokens: list[str] = []
    flags: list[bool] = []
    for word, flag in zip(reference, overlapped_flags(reference), strict=True):
        for token in normalize(word.text).split():
            tokens.append(token)
            flags.append(flag)

    result = jiwer.process_words(" ".join(tokens), normalize(hypothesis))
    hit = [False] * len(tokens)
    for chunk in result.alignments[0]:
        if chunk.type == "equal":
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                hit[i] = True

    counts = {}
    for group in (False, True):
        members = [ok for ok, flag in zip(hit, flags, strict=True) if flag is group]
        counts[group] = (members.count(False), len(members))
    return counts


def main() -> None:
    report = json.loads(Path("results/stt_benchmark.json").read_text(encoding="utf-8"))
    output: dict[str, dict[str, float]] = {}
    for row in report["models"]:
        totals = {False: [0, 0], True: [0, 0]}
        for meeting_id in report["meetings"]:
            path = Path("outputs") / f"{meeting_id}.{row['model']}.json"
            transcript = Transcript.model_validate_json(
                path.read_text(encoding="utf-8")
            )
            reference = load_reference(meeting_id, Path("data"))
            for group, (missed, total) in miss_counts(
                reference, transcript.text
            ).items():
                totals[group][0] += missed
                totals[group][1] += total
        (alone_missed, alone), (both_missed, both) = totals[False], totals[True]
        output[row["model"]] = {
            "miss_rate_single_speaker": round(alone_missed / alone, 4),
            "miss_rate_overlapped": round(both_missed / both, 4),
            "overlapped_share": round(both / (alone + both), 4),
        }
        print(row["model"], output[row["model"]])
    Path("results/stt_overlap.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
