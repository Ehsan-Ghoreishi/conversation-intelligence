"""Access to the AMI Meeting Corpus (CC BY 4.0).

Only the pieces the pipeline needs: the headset-mix audio of a meeting and the
manual word annotations, which are stored as one XML file per speaker.
"""

import zipfile
from pathlib import Path
from xml.etree import ElementTree

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from meeting_intel.schemas import Word

BASE_URL = "https://groups.inf.ed.ac.uk/ami"
ANNOTATIONS_ARCHIVE = "ami_public_manual_1.6.2.zip"


def _session() -> requests.Session:
    """The corpus server sometimes answers 503 for a short while, so retry."""
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(500, 502, 503, 504))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def download(url: str, destination: Path) -> Path:
    """Stream `url` to `destination`; an existing file is reused."""
    if destination.exists():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with _session().get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
    # Rename last, so an interrupted download is never mistaken for a complete one.
    partial.rename(destination)
    return destination


def fetch_meeting(meeting_id: str, data_dir: Path) -> Path:
    """Download the audio and annotations for one meeting; return the audio path."""
    annotations = data_dir / "annotations"
    if not (annotations / "words").is_dir():
        archive = download(
            f"{BASE_URL}/AMICorpusAnnotations/{ANNOTATIONS_ARCHIVE}",
            data_dir / ANNOTATIONS_ARCHIVE,
        )
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(annotations)

    filename = f"{meeting_id}.Mix-Headset.wav"
    return download(
        f"{BASE_URL}/AMICorpusMirror/amicorpus/{meeting_id}/audio/{filename}",
        data_dir / "audio" / filename,
    )


def parse_words(xml_path: Path, speaker: str) -> list[Word]:
    """Read spoken words from one speaker file, skipping punctuation and non-speech."""
    words = []
    for element in ElementTree.parse(xml_path).getroot():
        start, end = element.get("starttime"), element.get("endtime")
        if element.tag != "w" or element.get("punc") == "true":
            continue
        if start is None or end is None or not element.text:
            continue
        words.append(
            Word(text=element.text, start=float(start), end=float(end), speaker=speaker)
        )
    return words


def load_reference(
    meeting_id: str, data_dir: Path, max_pause: float = 0.5
) -> list[Word]:
    """Merge all speakers into one reference sequence.

    Sorting single words by time would interleave people who talk over each
    other and penalise a correct transcript. Words are therefore grouped into
    utterances (split at pauses longer than `max_pause`) and whole utterances
    are ordered by their start time.
    """
    files = sorted(
        (data_dir / "annotations" / "words").glob(f"{meeting_id}.*.words.xml")
    )
    if not files:
        raise FileNotFoundError(f"No word annotations for meeting {meeting_id!r}")

    utterances: list[list[Word]] = []
    for path in files:
        speaker = path.name.split(".")[1]
        current: list[Word] = []
        for word in parse_words(path, speaker):
            if current and word.start - current[-1].end > max_pause:
                utterances.append(current)
                current = []
            current.append(word)
        if current:
            utterances.append(current)

    utterances.sort(key=lambda utterance: utterance[0].start)
    return [word for utterance in utterances for word in utterance]
