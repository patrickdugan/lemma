"""Tests for strict Bend --verdict enforcement and ~/.elan/bin discovery."""
import os

from lemma import prove


def test_strict_mode_always_uses_verdict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    monkeypatch.setenv("LEMMA_BEND_ALLOW_CHECK_ONLY", "1")
    assert prove._verdict_flag() == "--verdict"


def test_default_mode_uses_verdict_unless_explicitly_opted_in(monkeypatch):
    monkeypatch.delenv("LEMMA_STRICT", raising=False)
    monkeypatch.delenv("LEMMA_BEND_ALLOW_CHECK_ONLY", raising=False)
    assert prove._verdict_flag() == "--verdict"
    monkeypatch.setenv("LEMMA_BEND_ALLOW_CHECK_ONLY", "1")
    assert prove._verdict_flag() == "--check-only"


def test_verdict_env_prepends_elan_bin_when_lean_not_on_path(monkeypatch, tmp_path):
    elan = tmp_path / ".elan" / "bin"
    elan.mkdir(parents=True)
    (elan / "lean").write_text("#!/bin/sh\n")
    monkeypatch.delenv("BENDTT", raising=False)
    monkeypatch.setattr(prove.shutil, "which", lambda _name: None)
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(elan) if p == "~/.elan/bin" else p)
    env = prove._verdict_env()
    assert env is not None
    assert env["PATH"].split(os.pathsep)[0] == str(elan)
