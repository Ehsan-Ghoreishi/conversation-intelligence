from pathlib import Path

from meeting_intel.ami_summaries import load_reference_items


def test_placeholder_sentences_are_not_items(tmp_path: Path) -> None:
    folder = tmp_path / "annotations" / "abstractive"
    folder.mkdir(parents=True)
    (folder / "TEST1.abssumm.xml").write_text(
        '<nite:root xmlns:nite="http://nite.sourceforge.net/">'
        "<actions><sentence>Ana will send the plan.</sentence></actions>"
        "<decisions><sentence>NA.</sentence></decisions>"
        "</nite:root>"
    )

    items = load_reference_items("TEST1", tmp_path)

    assert items.actions == ["Ana will send the plan."]
    assert items.decisions == []
