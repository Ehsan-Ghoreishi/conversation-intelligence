import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from meeting_intel.schemas import Word
from meeting_intel.web.server import create_app
from meeting_intel.web.view import locate, utterances

WORDS = [
    Word(text=text, start=float(i), end=i + 0.8, speaker="0")
    for i, text in enumerate(["so", "we", "will", "use", "a", "rubber", "case", "okay"])
]


def test_a_quote_is_located_in_time() -> None:
    assert locate("we will use a rubber case.", WORDS) == (1.0, 6.8)


def test_an_invented_quote_has_no_time() -> None:
    assert locate("the price is twenty five euros", WORDS) is None


def test_long_pauses_and_speaker_changes_split_utterances() -> None:
    words = [
        Word(text="a", start=0, end=1, speaker="0"),
        Word(text="b", start=5, end=6, speaker="0"),
        Word(text="c", start=6, end=7, speaker="1"),
    ]

    assert [u["text"] for u in utterances(words)] == ["a", "b", "c"]


def test_live_socket_transcribes_chunks_and_refuses_other_sites() -> None:
    def fake(samples: np.ndarray, offset: float) -> list[Word]:
        return [Word(text=f"at{offset:.0f}", start=offset, end=offset + 1)]

    client = TestClient(create_app(lambda: fake))
    with client.websocket_connect("/api/live?seconds=2") as socket:
        assert socket.receive_json() == {"ready": True}
        socket.send_bytes(np.zeros(3 * 16000, dtype="<f4").tobytes())
        assert socket.receive_json()["text"] == "at0"
        socket.send_text("stop")
        assert socket.receive_json()["text"].startswith("at")
        assert socket.receive_json() == {"done": True}

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            "/api/live", headers={"origin": "http://evil.example"}
        ) as socket,
    ):
        socket.receive_json()

    refused = client.post(
        "/api/analyse",
        files={"file": ("a.wav", b"x")},
        headers={"origin": "http://evil.example"},
    )
    assert refused.status_code == 403
