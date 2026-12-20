import json

from ecoprompt import api


def test_exact_mode_removes_duplicates_and_ledger_has_no_text(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LEDGER", tmp_path / "ledger.jsonl")
    s = "The bridge opened to traffic in 1937 after four years of construction. "
    text = s * 3 + "Its main span is 1,280 metres long and was the longest in the world until 1964. " * 4
    r = api.compress_text(text, mode="exact", min_tokens=0)
    assert r["tokens_out"] < r["tokens_in"]
    assert r["text"].count("opened to traffic") == 1
    assert r["semantic_deletions"] == []
    line = (tmp_path / "ledger.jsonl").read_text()
    assert "bridge" not in line and json.loads(line)["in"] == r["tokens_in"]


def test_short_input_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LEDGER", tmp_path / "ledger.jsonl")
    r = api.compress_text("Short. Short.", log=False)
    assert r["skipped"] and r["tokens_out"] == r["tokens_in"]


def test_modes_and_old_names():
    import pytest
    assert api.resolve_mode("exact") == "green" and api.resolve_mode("safe") == "cost-saver"
    assert api.resolve_mode("rag") == "rag"
    with pytest.raises(ValueError):
        api.resolve_mode("turbo")


def test_default_mode_is_green(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "LEDGER", tmp_path / "ledger.jsonl")
    s = "The bridge opened to traffic in 1937 after four years of construction. "
    r = api.compress_text(s * 3, min_tokens=0)
    assert r["mode"] == "green" and r["semantic_deletions"] == [] and "energy_note" not in r
    assert json.loads((tmp_path / "ledger.jsonl").read_text())["mode"] == "green"
