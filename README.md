# Conversation Intelligence

Turns a recording of a work meeting into a structured record: who said what,
what was decided, and which action items have an owner and a deadline.

Status: early development. Transcription and word error rate work on the
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

## Run

Requires [uv](https://docs.astral.sh/uv/). The first run downloads the Whisper
model, the AMI annotations and the meeting audio.

```bash
uv sync
uv run python -m meeting_intel ES2004a --model base.en
```

## Baseline

One meeting so far, so this is a smoke test and not a benchmark.

| Meeting | Audio | Model | WER | Real-time factor |
|---|---|---|---|---|
| ES2004a (headset mix, 17.5 min) | English | faster-whisper `base.en`, int8, 4 CPU cores | 0.305 | 0.11 |

## Roadmap

- [x] Transcription baseline and WER on one AMI meeting
- [ ] Comparison of several speech-to-text models (WER, speed)
- [ ] Speaker diarization, overlap handling, DER
- [ ] Structured extraction of decisions and action items
- [ ] LLM judge with a rubric, calibrated against human ratings
- [ ] Streaming mode: time to first token, accuracy loss against offline
- [ ] Spoken summary (TTS), time to first audio

## Data

AMI Meeting Corpus, licensed CC BY 4.0. Audio and annotations are downloaded
on demand and are not stored in this repository.

## Known limits

- References merge all speakers into one sequence ordered by utterance start;
  overlapping speech still affects WER.
- Number formats are not normalised.
