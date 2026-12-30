# Conversation Intelligence

Turns a recording of a work meeting into a structured record: who said what,
what was decided, and which action items have an owner and a deadline.

Status: early development. Transcription and speaker diarization are measured on the
[AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

## Run

Requires [uv](https://docs.astral.sh/uv/). The first run downloads the Whisper
model, the diarization models, the AMI annotations and the meeting audio.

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

## Speaker diarization

sherpa-onnx with pyannote segmentation 3.0, one of three speaker embedding models,
and clustering. No access token is needed. The distance threshold, which decides
how many speakers there are, was chosen per model on three development meetings
(ES2011a, IS1008a, TS3004a) and then applied to the three test meetings.

References are built from the AMI word annotations (pauses up to 0.5 s bridged).
*Strict* scores every instant including overlap; *collar* ignores 0.25 s on each
side of reference boundaries.

| Embedding | Threshold | Dev DER | Test DER strict | Test DER collar | Speakers found (truth: 4, 4, 4) |
|---|---|---|---|---|---|
| campplus | 1.0 | 0.182 | 0.192 | 0.120 | 4, 5, 4 |
| resnet34 | 0.9 | 0.222 | 0.194 | 0.120 | 5, 7, 7 |
| titanet-small | 1.0 | 0.230 | 0.248 | 0.176 | 3, 3, 4 |

`campplus` at 1.0 is the default because it won on the development meetings.

- **Test error for `campplus`:** missed speech 0.104, false alarm 0.045, speaker
  confusion 0.044.
- **Overlap:** DER drops from 0.192 to 0.141 when overlapped regions are not
  scored.
- **The threshold is fragile:** on the development meetings `campplus` found up to
  34 speakers at 0.7 and as few as 2 at 1.1.
- **Speed:** about 0.08 real-time factor on 4 CPU cores.

### Who said what

Words are assigned to the speaker whose turn covers them most. Among words the
transcript got right, the share given to the correct speaker:

| Transcript | Attribution accuracy |
|---|---|
| parakeet-tdt-0.6b-v2 | 0.957 |
| large-v3-turbo | 0.951 |

A single transcript stream has one word at any instant, so when two people talk
at once only one of them keeps the words.

```bash
uv run python -m meeting_intel IS1009a --model large-v3-turbo --speakers
```

```bash
uv run python -m meeting_intel.evaluation.diarization_benchmark
```

```bash
uv run python -m meeting_intel.evaluation.attribution
```

## Decisions and action items

An LLM with structured output turns the speaker-labelled transcript into a
summary, decisions and action items. Owner and deadline stay `null` unless the
meeting states them, and every item must quote the transcript. A string-matching
check flags quotes that are not there.

AMI's human-written summaries list decisions and actions per meeting and are the
reference for evaluation.

First run on the three test meetings (transcripts from `large-v3-turbo` with
speaker labels). Each cell is decisions / action items.

| Meeting | Human reference | gpt-4o-mini | gpt-5.4-mini |
|---|---|---|---|
| ES2004a | 0 / 1 | 0 / 2 | 3 / 2 |
| IS1009a | 4 / 3 | 0 / 1 | 4 / 4 |
| TS3003a | 6 / 1 | 0 / 1 | 3 / 3 |

- Every extracted item quoted words that are in the transcript. That does not
  make the item correct: some are side remarks reported as decisions or tasks.
- Counts are not accuracy. Matching items against the reference needs a judge,
  which is the next stage.
- `gpt-4o-mini` returned no decisions at all. Both models missed reference
  decisions such as the selling price, stated in the meeting as a given.
- No meeting states a calendar deadline; `gpt-5.4-mini` reports relative ones
  such as "the next meeting".
- Output differs between runs even at temperature 0.
- Each call took 2 to 4 seconds with 2,500 to 3,500 input tokens.

`gpt-5.4-mini` is the provisional default, pending the judge. The prompt has not
been tuned; any tuning will use the development meetings.

The command needs an OpenAI API key in `OPENAI_API_KEY`:

```bash
uv run python -m meeting_intel.extraction outputs/IS1009a.large-v3-turbo.dialogue.txt
```

## LLM judge

A second, larger model (`gpt-5.4`) grades the extracted items against a written
rubric (`meeting_intel/judge/rubric.py`): is the item supported by the
transcript, is it really a decision or an action item, and which of the human
reference items are covered.

To calibrate it, a person rates randomly ordered questions (68 in total, at
least the first 25) without seeing the
extracting model or the judge's verdict. Questions from the development meetings
are used to revise the rubric; questions from the test meetings are held out to
report agreement and Cohen's kappa.

**The human ratings are not in yet, so the judge is uncalibrated** and its
verdicts should not be read as quality scores.

```bash
uv run python -m meeting_intel.judge.sample
```

```bash
uv run python -m meeting_intel.judge.run
```

```bash
uv run python -m meeting_intel.judge.agreement
```

## Roadmap

- [x] Transcription baseline and WER on one AMI meeting
- [x] Comparison of several speech-to-text models (WER, speed)
- [x] Speaker diarization, overlap handling, DER
- [x] Structured extraction of decisions and action items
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
