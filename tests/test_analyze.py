"""Tests for the matrix building and rank selection."""
import json
import os
import sys

import numpy as np
import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import analyze  # noqa: E402
import fetch_metrics  # noqa: E402


def test_pick_score_prefers_the_most_samples():
    metric = {"gpqa_pass@1:1_samples": 0.0, "gpqa_pass@1:8_samples": 0.75, "gpqa_pass@1:4_samples": 0.5}
    key, n = fetch_metrics.pick_score(metric)
    assert key == "gpqa_pass@1:8_samples"
    assert n == 8


def test_pick_score_skips_empty_fields():
    key, _ = fetch_metrics.pick_score({"a_pass@1:8_samples": None, "b_pass@1:2_samples": 1.0})
    assert key == "b_pass@1:2_samples"


def test_pick_score_skips_list_fields_and_prefers_strict():
    metric = {
        "inst_level_loose_acc": [True, True],
        "inst_level_strict_acc": [True],
        "prompt_level_loose_acc": 1,
        "prompt_level_strict_acc": 1,
    }
    key, n = fetch_metrics.pick_score(metric)
    assert key == "prompt_level_strict_acc"
    assert n == 1


def test_pick_score_gives_up_when_nothing_is_scalar():
    assert fetch_metrics.pick_score({"a": [1, 2], "b": None}) == (None, None)


def test_total_tokens_flattens_nesting():
    assert fetch_metrics.total_tokens([[3], [4, 5]]) == 12
    assert fetch_metrics.total_tokens(None) is None
    assert fetch_metrics.total_tokens([]) == 0


def _write_raw(tmp_path, variant, bench, rows):
    path = tmp_path / ("%s__%s.json" % (variant, bench))
    path.write_text(json.dumps({
        "variant": variant, "benchmark": bench, "score_key": "k",
        "samples_per_item": 8, "n_items": len(rows), "bytes_pulled": 10,
        "bytes_full_file": 1000, "rows": rows,
    }), encoding="utf-8")


@pytest.fixture
def fake_raw(tmp_path, monkeypatch):
    rows_a = [{"item": "1", "score": 1.0, "tokens": 100}, {"item": "2", "score": 0.0, "tokens": 100}]
    rows_b = [{"item": "1", "score": 0.5, "tokens": 50}, {"item": "3", "score": 0.0, "tokens": 50}]
    _write_raw(tmp_path, "M1", "benchA", rows_a)
    _write_raw(tmp_path, "M2", "benchA", rows_b)
    # benchB exists for M1 only, so it must be dropped.
    _write_raw(tmp_path, "M1", "benchB", rows_a)
    monkeypatch.setattr(analyze, "RAW", str(tmp_path))
    return analyze.load_raw()


def test_only_shared_benchmarks_and_items_survive(fake_raw):
    keys, variants, scores, benchmarks = analyze.build_matrix(fake_raw)
    assert benchmarks == ["benchA"]
    assert variants == ["M1", "M2"]
    assert keys == [("benchA", "1")]
    assert scores.tolist() == [[1.0, 0.5]]


def test_empty_records_are_skipped(tmp_path, monkeypatch):
    _write_raw(tmp_path, "M1", "benchA", [])
    monkeypatch.setattr(analyze, "RAW", str(tmp_path))
    assert analyze.load_raw() == {}


def test_rank_selection_finds_a_planted_rank():
    rng = np.random.default_rng(3)
    W = rng.random((300, 3))
    H = rng.random((3, 20))
    errors = np.clip(W @ H / (W @ H).max(), 0, 1)
    scan = analyze.pick_rank(errors, [1, 2, 3, 5], holdout=0.1, repeats=2, seed=1)
    best = min(scan, key=lambda r: r["holdout_rmse"])["rank"]
    assert best >= 3
    assert scan[0]["holdout_rmse"] > scan[2]["holdout_rmse"]
