# Conversation Intelligence

[![CI](https://github.com/Ehsan-Ghoreishi/conversation-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Ehsan-Ghoreishi/conversation-intelligence/actions/workflows/ci.yml)
[![Demo site](https://github.com/Ehsan-Ghoreishi/conversation-intelligence/actions/workflows/pages.yml/badge.svg)](https://ehsan-ghoreishi.github.io/conversation-intelligence/)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)

Turns a recording of a work meeting into a structured record: who said what,
what was decided, and which action items have an owner and a deadline.

Built and measured on the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/):
speech-to-text, speaker diarization, structured extraction, an LLM judge
calibrated against a human, simulated live transcription and a spoken summary.

**[Open the live demo](https://ehsan-ghoreishi.github.io/conversation-intelligence/)**: three analysed meetings in the browser.

![Web app with speaker timeline](docs/images/web.png)

Every decision and action item is linked to the moment it was said. See
[Web app](#web-app).

## About

After a meeting, the useful part is short: what was decided, who does what, and
by when. This project extracts that from the recording and lets the reader check
every item by playing the moment it was said.

The goal is not only a working pipeline but a measured one. Each stage has
alternatives compared on the same data, a metric, and a record of where it
fails.

- **Compared:** six speech-to-text models, three speaker-embedding models, three
  extraction models, and chunked processing against offline processing.
- **Measured:** WER, DER, attribution accuracy, judged precision and coverage,
  latency to first output.
- **Checked:** the LLM judge against blind human ratings; quoted evidence against
  the transcript.

## How it works

```mermaid
flowchart LR
    A[Recording] --> S[Speech-to-text]
    A --> D[Diarization]
    S --> L[Transcript with speakers]
    D --> L
    L --> E[LLM extraction]
    E --> R[Summary, decisions, action items]
    R --> T[Text-to-speech]
```

## Results at a glance

| Stage | Choice | Result on test meetings |
|---|---|---|
| Speech-to-text | large-v3-turbo | WER 0.200 |
| Diarization | pyannote segmentation + CAM++ | DER 0.192 (0.120 with collar) |
| Extraction | gpt-5.5 | precision 0.83, coverage 0.54 (12 meetings) |
| Live transcription | parakeet, 10 s chunks cut at pauses | WER 0.203, median latency 4.3 s |
| Spoken summary | gpt-4o-mini-tts | first audio after 1.2 s |

## Run

Requires [uv](https://docs.astral.sh/uv/) and, for extraction and speech, an
OpenAI API key in `OPENAI_API_KEY`. The first run downloads the models.

```bash
uv sync
```

```bash
uv run python -m meeting_intel.web.server
```

Then open http://127.0.0.1:8000.

To score one AMI meeting from the command line, without an API key:

```bash
uv run python -m meeting_intel ES2004a --model base.en --speakers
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
  See the streaming results below.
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

The command needs an OpenAI API key in `OPENAI_API_KEY`:

```bash
uv run python -m meeting_intel.extraction outputs/IS1009a.large-v3-turbo.dialogue.txt
```

`gpt-5.5` is the default after judge scoring, described below. In a first run,
`gpt-4o-mini` returned no decisions at all on the three test meetings. Output
differs between runs of the same model.

## LLM judge

`gpt-5.4` grades extracted items against a written rubric
(`meeting_intel/judge/rubric.py`): is the item supported by the transcript, is it
really a decision or an action item, and which human reference items are covered.

### Calibration against a human

One person rated 25 questions, drawn in random order from 68, without seeing the
extracting model or the judge's verdict. Rubric `v2` was written from the
disagreements on development meetings only.

| Criterion | Dev `v1` | Dev `v2` | Test `v1` | Test `v2` |
|---|---|---|---|---|
| Correct type | 0.88 (κ 0.75), n=8 | 0.75 (κ 0.50) | 0.89 (κ 0.73), n=9 | 0.89 (κ 0.73) |
| Supported | 0.63 (κ -0.20), n=8 | 0.88 (κ 0.00) | 1.00, n=9 | 1.00 |
| Covered | 0.75 (κ 0.50), n=4 | 1.00 (κ 1.00) | 1.00 (κ 1.00), n=4 | 1.00 (κ 1.00) |

Cells are raw agreement. The samples are small and come from one rater, so these
numbers are indicative only. κ is uninformative where almost every answer is
"yes".

### Extraction quality

Judged with rubric `v2`. Precision is the share of extracted items that are
supported and of the right type. Coverage is the share of human reference items
that were extracted. Choices were made on dev and then measured on test.

| Extractor | Dev precision | Dev coverage | Test precision | Test coverage |
|---|---|---|---|---|
| gpt-5.4-mini | 0.61 (11/18) | 0.36 (4/11) | 0.47 (9/19) | 0.33 (5/15) |
| gpt-5.4-mini, revised prompt | 0.59 (13/22) | 0.45 (5/11) | 0.50 (7/14) | 0.33 (5/15) |
| **gpt-5.5** | 0.88 (15/17) | 0.36 (4/11) | 0.64 (7/11) | 0.33 (5/15) |

- The revised prompt was not adopted: its gain on dev did not carry over.
- `gpt-5.5` is the default for its higher precision.
- **Coverage is the weak point:** two thirds of the reference items are missed.
- On test, `gpt-5.5` quoted evidence that the string check could not find for 3
  of its 11 items.

```bash
uv run python -m meeting_intel.judge.score results/extraction/gpt-5.5 --split test
```

```bash
uv run python -m meeting_intel.judge.agreement --judge judge_v2.json
```

### Extraction on the full test set

The three test meetings above are all project kick-offs with few decisions. The
default (`gpt-5.5`, one pass) was then scored on all twelve AMI scenario test
meetings, four sessions from each of three teams. Same judge and rubric.

| Meetings | Extracted items | Precision | Reference items | Coverage |
|---|---|---|---|---|
| All 12 | 84 | 0.83 | 82 | 0.54 |
| 9 not used before | 73 | 0.86 | 67 | 0.57 |
| First 3 (earlier result) | 11 | 0.64 | 15 | 0.33 |

- The system did not change between these rows; the three kick-off meetings are
  harder than the rest.
- The string check found the quoted evidence for 79 of 84 items.
- The judge was calibrated on 25 ratings from one person, so read these numbers
  as estimates.

On the twelve development meetings, 71 reference items were traced: 32 found,
15 present in the automatic transcript but not extracted, 12 extracted only from
the human transcript, and 12 without support the judge could find in it
(`results/error_analysis_dev.json`, one run each). A part-wise extraction
strategy (`meeting_intel/extraction/chunked.py`) is implemented but has not been
evaluated.

## Live transcription

The recording is replayed chunk by chunk on a simulated clock with `parakeet`.
A chunk is processed when it has fully arrived and the previous one is done.
Latency is the time from the end of a word until it is shown. *Pause* moves each
cut to the quietest moment near the end of the chunk.

| Chunk | Cut | WER standard | Latency p50 | Latency p95 |
|---|---|---|---|---|
| 2 s | fixed | 0.344 | 1.0 s | 1.9 s |
| 2 s | pause | 0.305 | 0.8 s | 1.7 s |
| 5 s | fixed | 0.280 | 2.4 s | 4.8 s |
| 5 s | pause | 0.235 | 2.1 s | 4.2 s |
| 10 s | fixed | 0.222 | 5.1 s | 9.7 s |
| 10 s | pause | 0.203 | 4.3 s | 8.5 s |
| 20 s | fixed | 0.209 | 10.6 s | 19.5 s |
| 20 s | pause | 0.196 | 8.2 s | 16.9 s |
| offline, with VAD | - | 0.226 | - | - |

- **Cutting at pauses** lowers WER at every chunk size.
- **Short chunks** cost accuracy: 0.305 at 2 s against 0.196 at 20 s.
- **VAD costs `parakeet` accuracy.** 20 s chunks without voice activity detection
  beat the offline path on test (0.196 against 0.226) and on development
  meetings (0.235 against 0.250). On development meetings `large-v3-turbo`
  remains more accurate (0.206).
- **Throughput:** 14 to 52 words per second of processing; all settings run far
  faster than real time.
- Live diarization is not implemented; speakers are assigned offline.

```bash
uv run python -m meeting_intel.streaming.benchmark
```

## Web app

Three analysed AMI test meetings with audio, a timeline of who spoke when, and
decisions and action items that play the quoted moment. With the local server it
also analyses an uploaded recording and transcribes the microphone live.

- A quote is located by matching it against the timed transcript; 32 of the 33
  items in the three examples were placed.
- Speakers with under 3% of the talk time share the row *Other*. They are mostly
  diarization errors: every AMI meeting here has four participants.
- The folder `meeting_intel/web/static` is a complete static site; without the
  server the upload and microphone panels stay hidden.
- The server listens on the local machine only and refuses requests from other
  websites. It has no user accounts and is not meant to be exposed.

```bash
uv run python -m meeting_intel.web.export
```

## Online latency

Median of 9 calls each, measured from a cloud machine.

| Step | Model | First output | Total |
|---|---|---|---|
| Extraction | gpt-5.5 | 7.4 s to first token | 10.4 s |
| Spoken summary | gpt-4o-mini-tts | 1.2 s to first audio | 8.6 s |

Streaming the speech lets playback start about seven seconds before the file is
complete. Extraction spends most of its time before the first token, so
streaming its text would gain little.

```bash
uv run python -m meeting_intel.evaluation.latency
```

## Project layout

| Path | Contents |
|---|---|
| `meeting_intel/stt` | Speech-to-text backends |
| `meeting_intel/diarization` | Speaker turns and word attribution |
| `meeting_intel/extraction` | Structured record and evidence check |
| `meeting_intel/judge` | Rubric, LLM judge, human calibration |
| `meeting_intel/evaluation` | WER, DER, overlap, latency, error analysis |
| `meeting_intel/streaming` | Chunked live-transcription simulation |
| `meeting_intel/speech` | Spoken summary |
| `meeting_intel/web` | Local server and static demo site |
| `results` | Numbers behind the tables above |

```bash
uv run ruff check . && uv run mypy meeting_intel tests && uv run pytest
```

## Possible next steps

- Separate overlapping voices, or use the per-speaker headset channels.
- Raise coverage: evaluate part-wise extraction on the development meetings.
- More human ratings from a second rater, to report agreement between people.
- Speaker labels in live mode.

## Data

AMI Meeting Corpus, licensed CC BY 4.0. The full corpus is not stored here; audio
and annotations are downloaded on demand. If the corpus server is down,
the audio can be fetched from the
[diarizers-community/ami](https://huggingface.co/datasets/diarizers-community/ami)
copy:

```bash
uv run python -m meeting_intel.ami_mirror
```

The demo site contains three of these meetings as compressed audio, with
automatically generated transcripts and summaries. The MIT license covers the
code, not the corpus.

## Known limits

- References merge all speakers into one sequence ordered by utterance start;
  overlapping speech still affects WER.
- Speech-to-text, diarization and live results use three meetings; extraction
  uses twelve. One run each; timings come from a shared cloud machine.
- Transcripts are cached in `outputs/` by meeting and model. Delete the folder
  after changing decoding settings.
- Live microphone transcription has no speaker labels and no extraction.
- The transcript leaves the machine for extraction and speech. Do not upload
  recordings that must not be sent to a third party.
