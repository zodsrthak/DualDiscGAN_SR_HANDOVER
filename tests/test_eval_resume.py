"""Resumable evaluation: incremental rows, failure recording, resume without repeats, identity guard."""
import csv
import json

import numpy as np
import pytest
import torch

from evaluate import evaluate_resumable
from utils.runrecord import ResumableRun

CFG = {"a": 1}


class DS:
    def __init__(self, n=5, bad=()):
        self.pairs = [(f"{i:04d}", "", "") for i in range(n)]
        self.bad, self.calls = set(bad), []

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        self.calls.append(i)
        if i in self.bad:
            raise ValueError(f"broken image {i}")
        g = torch.Generator().manual_seed(i)
        hr = torch.rand(3, 64, 64, generator=g)
        lr = torch.nn.functional.avg_pool2d(hr[None], 4)[0]
        return {"name": self.pairs[i][0], "lr": lr, "hr": hr}


def up(lr_u8):
    return np.repeat(np.repeat(lr_u8, 4, 0), 4, 1)


def run_eval(tmp_path, ds, **kw):
    run = ResumableRun(str(tmp_path), {"m": "x"}, CFG, **kw)
    return run, evaluate_resumable(up, ds, run, log=lambda *_: None)


def test_failure_recorded_then_resume_retries_only_missing(tmp_path):
    ds = DS(bad={2})
    run, (rows, summ, failed) = run_eval(tmp_path, ds)
    assert failed == ["0002"] and not summ["complete"] and summ["missing"] == ["0002"]
    fails = [json.loads(x) for x in open(tmp_path / "failures.jsonl")]
    assert fails[0]["name"] == "0002" and "broken image 2" in fails[0]["error"] and fails[0]["traceback"]
    ds2 = DS()  # image fixed
    run2, (rows2, summ2, failed2) = run_eval(tmp_path, ds2, resume=True)
    assert ds2.calls == [2]  # finished images are not recomputed
    assert summ2["complete"] and not failed2 and len(rows2) == 5
    assert len(json.load(open(tmp_path / "run.json"))["starts"]) == 2


def test_resumed_equals_uninterrupted(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _, (rows_a, summ_a, _) = run_eval(a, DS())
    run_eval(b, DS())
    lines = open(b / "per_image.csv").read().splitlines()
    open(b / "per_image.csv", "w").write("\n".join(lines[:3]) + "\n")  # "crash" after 2 images
    _, (rows_b, summ_b, _) = run_eval(b, DS(), resume=True)
    assert open(a / "per_image.csv").read() == open(b / "per_image.csv").read()
    assert rows_a == rows_b and summ_a == summ_b  # floats round-trip exactly through the CSV


def test_rows_written_incrementally(tmp_path):
    ds = DS(n=3, bad={2})
    run_eval(tmp_path, ds)
    with open(tmp_path / "per_image.csv") as f:
        assert [r["name"] for r in csv.DictReader(f)] == ["0000", "0001"]


def test_guards(tmp_path):
    run_eval(tmp_path, DS())
    with pytest.raises(SystemExit, match="--resume"):
        ResumableRun(str(tmp_path), {"m": "x"}, CFG)
    with pytest.raises(SystemExit, match="identity changed"):
        ResumableRun(str(tmp_path), {"m": "y"}, CFG, resume=True)
    with pytest.raises(SystemExit, match="identity changed"):
        ResumableRun(str(tmp_path), {"m": "x"}, {"a": 2}, resume=True)  # config changed
    ResumableRun(str(tmp_path), {"m": "y"}, CFG, overwrite=True)
    assert not (tmp_path / "per_image.csv").exists()
