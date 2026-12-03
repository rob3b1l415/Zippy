"""Offline guards for the detector wrappers: no network, make_req is monkeypatched."""
import pytest

import contentatscale_detect as ct
import crossplag_detect as cp
import openai_detect as oa
import gptzero_detect as gz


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


def test_openai_average_ignores_failed_chunks(monkeypatch):
    calls = {"n": 0}

    def fake(text):
        calls["n"] += 1
        return None if calls["n"] % 2 == 0 else ("AI", 1.0)

    monkeypatch.setattr(oa, "make_req", fake)
    out = oa.run_on_text_chunked(("word " * 1000).strip(), chunk_size=100)
    assert out is not None
    assert out == ("AI", 1.0)


def test_gptzero_missing_fields_returns_none(monkeypatch):
    monkeypatch.setattr(gz, "make_req", lambda text: {"average_generated_prob": 0.9})
    assert gz.classify_text("x") is None


def test_gptzero_scores_above_half_as_ai(monkeypatch):
    monkeypatch.setattr(gz, "make_req", lambda text: {"average_generated_prob": 0.9,
                                                     "completely_generated_prob": 0.8})
    assert gz.classify_text("x") == ("AI", 0.8)
