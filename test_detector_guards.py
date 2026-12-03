"""Offline guards for the detector wrappers: no network, make_req is monkeypatched."""
import pytest

import contentatscale_detect as ct
import crossplag_detect as cp


def test_contentatscale_failed_request_returns_none(monkeypatch):
    monkeypatch.setattr(ct, "make_req", lambda text: None)
    assert ct.classify_text("x") is None


def test_contentatscale_non_numeric_score_returns_none(monkeypatch):
    monkeypatch.setattr(ct, "make_req", lambda text: "not-a-score")
    assert ct.classify_text("x") is None


def test_contentatscale_score_is_percentage(monkeypatch):
    monkeypatch.setattr(ct, "make_req", lambda text: "73")
    assert ct.classify_text("x") == ("Human", pytest.approx(0.73))


def test_contentatscale_chunks_long_input(monkeypatch):
    calls = []
    monkeypatch.setattr(ct, "classify_text", lambda text: calls.append(text) or ("Human", 0.9))
    text = " ".join(["word"] * 2000)
    assert ct.run_on_text_chunked(text, chunk_size=3000) is not None
    assert len(calls) > 1


def test_crossplag_chunks_long_input(monkeypatch):
    calls = []
    monkeypatch.setattr(cp, "classify_text", lambda text: calls.append(text) or ("Human", 0.9))
    text = " ".join(["word"] * 2000)
    assert cp.run_on_text_chunked(text, chunk_size=3000) is not None
    assert len(calls) > 1
