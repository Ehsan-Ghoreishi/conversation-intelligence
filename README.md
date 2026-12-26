# Conversation Intelligence

Turns a recording of a work meeting into a structured record: who said what,
what was decided, and which action items have an owner and a deadline.

Status: early development. Six speech-to-text models are compared on the
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

## Run

Requires [uv](https://docs.astral.sh/uv/). The first run downloads the Whisper
model, the AMI annotations and the meeting audio.

```bash
uv sync
uv run python -m meeting_intel ES2004a --model base.en
```

## Speech-to-text comparison

Three meetings from three recording sites (ES2004a, IS1009a, TS3003a; 57 minutes
of headset-mix audio). WER is pooled over all reference words. All models run on
4 CPU cores with int8 weights; RTF is processing time divided by audio length.

| Model | WER basic | WER standard | Sub | Del | Ins | RTF |
|---|---|---|---|---|---|---|
| large-v3-turbo | 0.248 | 0.200 | 0.037 | 0.143 | 0.019 | 0.22 |
| distil-large-v3 | 0.262 | 0.204 | 0.042 | 0.147 | 0.014 | 0.16 |
| small.en | 0.269 | 0.215 | 0.037 | 0.168 | 0.009 | 0.17 |
| parakeet-tdt-0.6b-v2 | 0.251 | 0.226 | 0.052 | 0.156 | 0.018 | 0.04 |
| base.en | 0.287 | 0.231 | 0.058 | 0.160 | 0.013 | 0.08 |
| tiny.en | 0.319 | 0.267 | 0.077 | 0.170 | 0.020 | 0.06 |

*Basic* removes case and punctuation. *Standard* adds the Whisper English
normaliser (fillers, number formats, contractions). Sub, Del and Ins are rates
under *standard*.

### Overlapping speech

24% of reference words are spoken while another person is talking. The table
shows the share of reference words that were substituted or deleted (basic
normalisation).

| Model | One speaker | Overlapped |
|---|---|---|
| large-v3-turbo | 0.151 | 0.491 |
| distil-large-v3 | 0.166 | 0.508 |
| small.en | 0.172 | 0.534 |
| parakeet-tdt-0.6b-v2 | 0.130 | 0.544 |
| base.en | 0.193 | 0.538 |
| tiny.en | 0.218 | 0.576 |

Part of this gap can come from scoring a single output stream against merged
speakers, so it is not purely a model weakness.

### Model choice

- **Offline processing:** `large-v3-turbo`, the lowest standard WER.
- **Streaming candidate:** `parakeet-tdt-0.6b-v2`, about five times faster than
  turbo, with a similar basic WER and the fewest misses on single-speaker words.
  Its streaming behaviour is not tested yet.
- Gaps of a few thousandths between models are not meaningful on three meetings.

```bash
uv run python -m meeting_intel.evaluation.benchmark
```

```bash
uv run python -m meeting_intel.evaluation.overlap
```

## Roadmap

- [x] Transcription baseline and WER on one AMI meeting
- [x] Comparison of several speech-to-text models (WER, speed)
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
- Three meetings, one run each; timings come from a shared cloud machine.
- Transcripts are cached in `outputs/` by meeting and model. Delete the folder
  after changing decoding settings.
