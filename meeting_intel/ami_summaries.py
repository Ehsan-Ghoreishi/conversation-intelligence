"""Human-written decisions and actions from AMI, the reference for extraction."""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

# Annotators wrote these when there was nothing to list.
EMPTY = {"", "na", "n/a", "none"}


@dataclass(frozen=True)
class ReferenceItems:
    decisions: list[str]
    actions: list[str]


def load_reference_items(meeting_id: str, data_dir: Path) -> ReferenceItems:
    path = data_dir / "annotations" / "abstractive" / f"{meeting_id}.abssumm.xml"
    root = ElementTree.parse(path).getroot()

    def sentences(section: str) -> list[str]:
        texts = [(s.text or "").strip() for s in root.findall(f"{section}/sentence")]
        return [text for text in texts if text.lower().rstrip(".") not in EMPTY]

    return ReferenceItems(
        decisions=sentences("decisions"), actions=sentences("actions")
    )
