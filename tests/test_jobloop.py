"""Tests for the shared --jobs loop (srp26/bench/jobloop.py)."""

import pytest

from srp26.bench import jobloop


def test_sticky_cuda_error_records_and_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(jobloop, "failed_path", lambda s: tmp_path / s / "cuda_failed.jsonl")
    ran = []

    def run_job(set_label, j):
        ran.append(j["i"])
        if j["i"] == 1:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")

    jobs = [{"i": 0}, {"i": 1}, {"i": 2}]
    with pytest.raises(SystemExit) as e:
        jobloop.run_shard("t", jobs, run_job, 0)
    assert e.value.code == jobloop.CUDA_FATAL_EXIT and ran == [0, 1]
    # restart: job 1 is skipped, job 2 runs, normal exit
    ran.clear()
    with pytest.raises(SystemExit) as e:
        jobloop.run_shard("t", jobs, run_job, 0)
    assert e.value.code == 0 and ran == [0, 2]


def test_ordinary_error_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(jobloop, "failed_path", lambda s: tmp_path / "cf.jsonl")
    ran = []

    def run_job(set_label, j):
        ran.append(j["i"])
        if j["i"] == 0:
            raise KeyError("No selected LR")

    with pytest.raises(SystemExit) as e:
        jobloop.run_shard("t", [{"i": 0}, {"i": 1}], run_job, 0)
    assert e.value.code == 1 and ran == [0, 1]
