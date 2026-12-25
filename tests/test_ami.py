from pathlib import Path

from meeting_intel.ami import load_reference

TEMPLATE = """<?xml version="1.0" encoding="ISO-8859-1"?>
<nite:root xmlns:nite="http://nite.sourceforge.net/">{body}</nite:root>"""


def write_speaker(data_dir: Path, speaker: str, body: str) -> None:
    words = data_dir / "annotations" / "words"
    words.mkdir(parents=True, exist_ok=True)
    (words / f"TEST1.{speaker}.words.xml").write_text(TEMPLATE.format(body=body))


def test_overlapping_utterances_stay_contiguous(tmp_path: Path) -> None:
    write_speaker(
        tmp_path,
        "A",
        '<w starttime="1.0" endtime="1.4">we</w>'
        '<w starttime="1.5" endtime="1.9">start</w>'
        '<w starttime="1.9" endtime="1.9" punc="true">.</w>'
        '<vocalsound starttime="2.0" endtime="2.2" type="laugh"/>',
    )
    write_speaker(tmp_path, "B", '<w starttime="1.2" endtime="1.6">okay</w>')

    words = load_reference("TEST1", tmp_path)

    assert [(word.speaker, word.text) for word in words] == [
        ("A", "we"),
        ("A", "start"),
        ("B", "okay"),
    ]
