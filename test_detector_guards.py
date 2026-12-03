"""Offline guards for the detector wrappers: no network, make_req is monkeypatched."""
import pytest

import contentatscale_detect as ct


def test_contentatscale_failed_request_returns_none(monkeypatch):
    monkeypatch.setattr(ct, "make_req", lambda text: None)
    assert ct.classify_text("x") is None


def test_contentatscale_non_numeric_score_returns_none(monkeypatch):
    monkeypatch.setattr(ct, "make_req", lambda text: "not-a-score")
    assert ct.classify_text("x") is None


def test_contentatscale_score_is_percentage(monkeypatch):
    monkeypatch.setattr(ct, "make_req", lambda text: "73")
    assert ct.classify_text("x") == ("Human", pytest.approx(0.73))
