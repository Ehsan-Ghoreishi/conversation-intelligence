"""Upload a recording, get speakers, decisions, action items and a spoken summary."""

import sys
import tempfile
from pathlib import Path

import streamlit as st
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parents[1]))

from meeting_intel.diarization.sherpa_backend import SherpaDiarizer
from meeting_intel.process import MeetingResult, process, to_wav
from meeting_intel.speech.tts import spoken_script, synthesize
from meeting_intel.stt.registry import MODELS, build_transcriber


@st.cache_resource
def load_transcriber(model: str):  # type: ignore[no-untyped-def]
    return build_transcriber(model)


@st.cache_resource
def load_diarizer() -> SherpaDiarizer:
    return SherpaDiarizer()


def show(result: MeetingResult, speech: bytes) -> None:
    record = result.extraction.record
    st.subheader("Summary")
    st.write(record.summary)
    st.audio(speech, format="audio/mp3")
    st.caption("The voice is AI-generated.")

    st.subheader("Decisions")
    if record.decisions:
        st.table([d.model_dump() for d in record.decisions])
    else:
        st.write("None found.")

    st.subheader("Action items")
    if record.action_items:
        st.table([a.model_dump() for a in record.action_items])
    else:
        st.write("None found.")

    with st.expander("Transcript with speakers"):
        st.text(result.dialogue)


st.title("Conversation Intelligence")
st.caption(
    "Speech recognition and speaker diarization run locally. The transcript is "
    "sent to the OpenAI API for extraction and speech."
)
model = st.selectbox("Speech-to-text model", MODELS, index=MODELS.index("parakeet-v2"))
upload = st.file_uploader("Meeting recording", type=["wav", "mp3", "m4a", "flac"])

if upload and st.button("Analyse"):
    with st.spinner("Working"), tempfile.TemporaryDirectory() as folder:
        # A fixed name: the uploaded file name is never used as a path.
        source = Path(folder) / "upload"
        source.write_bytes(upload.getvalue())
        wav = to_wav(source, Path(folder) / "meeting.wav")
        client = OpenAI()
        result = process(wav, load_transcriber(model), load_diarizer(), client)
        speech = synthesize(
            spoken_script(result.extraction.record),
            Path(folder) / "summary.mp3",
            client,
        )
        st.session_state["output"] = (result, speech.path.read_bytes())

if "output" in st.session_state:
    show(*st.session_state["output"])
