import json

import pytest

from ecoprompt import api

S = "The bridge opened to traffic in 1937 after four years of construction. "
TEXT = S * 3 + "Its main span is 1,280 metres long and was the longest in the world until 1964. " * 4


def test_eco_mode_removes_exact_duplicates_from_non_rag_text_and_ledger_has_no_text(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LEDGER", tmp_path / "ledger.jsonl")
    r = api.compress_text(TEXT, min_tokens=0)
    assert r["mode"] == "eco" and r["skipped"].startswith("eco mode")
    assert r["tokens_out"] < r["tokens_in"] and r["text"].count("opened to traffic") == 1
    assert r["semantic_deletions"] == [] and "energy_note" not in r
    line = (tmp_path / "ledger.jsonl").read_text()
    assert "bridge" not in line and json.loads(line)["mode"] == "eco"


def test_short_input_gets_exact_deduplication_only(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LEDGER", tmp_path / "ledger.jsonl")
    r = api.compress_text(TEXT, mode="super", log=False)
    assert r["skipped"].startswith("under") and r["semantic_deletions"] == []
    assert r["text"].count("opened to traffic") == 1


def test_modes_and_earlier_names():
    assert api.resolve_mode("eco") == "eco" and api.resolve_mode("super") == "super"
    assert api.resolve_mode("safe") == "super" and api.resolve_mode("cost-saver") == "super"
    for bad in ("exact", "green", "turbo"):
        with pytest.raises(ValueError):
            api.resolve_mode(bad)
