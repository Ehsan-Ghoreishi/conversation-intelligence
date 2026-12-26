from meeting_intel.stt.parakeet_backend import words_from_tokens


def test_subword_tokens_are_joined_with_absolute_times() -> None:
    words = words_from_tokens(
        [" Ship", "ping", " Friday", "."], [0.0, 0.2, 0.5, 0.9], 10.0, 11.0
    )

    assert [(w.text, w.start, w.end) for w in words] == [
        ("Shipping", 10.0, 10.5),
        ("Friday.", 10.5, 11.0),
    ]
