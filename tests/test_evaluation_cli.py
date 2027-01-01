from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation import cli
from evaluation.data import load_evaluation_split
from evaluation.similarity import write_similarity_npz


def _write_perfect_similarities(layout, directory):
    for dataset in ("FIRE", "Vistel"):
        split = load_evaluation_split(layout, dataset)
        query_groups = np.asarray(split.query_groups, dtype=object)
        reference_groups = np.asarray(split.reference_groups, dtype=object)
        scores = (query_groups[:, None] == reference_groups[None, :]).astype(np.float64)
        write_similarity_npz(
            directory / f"{dataset}.npz",
            [sample.image_id for sample in split.queries],
            [sample.image_id for sample in split.references],
            scores,
        )


def test_cli_mock_writes_default_report(manifested_layout, capsys):
    layout = manifested_layout
    code = cli.main(["--dataset-root", str(layout.root), "--method", "mock", "--seed", "3"])
    output = capsys.readouterr().out
    assert code == 0
    assert "method : mock" in output
    assert "FIRE:" in output and "Vistel:" in output
    report_path = layout.processed_dir / "evaluation" / "mock.json"
    assert report_path.is_file()
    assert f"report : {report_path}" in output

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["method"] == "mock"
    assert report["task"] == "closed_set_identification"
    assert set(report["datasets"]) == {"FIRE", "Vistel"}
    for dataset in ("FIRE", "Vistel"):
        payload = report["datasets"][dataset]
        metrics = payload["metrics"]
        assert set(metrics) == {"group_level", "image_level", "verification"}
        assert metrics["group_level"]["top_k"].keys() == {"1", "5", "10"}
        assert metrics["verification"]["pairs"]["same"] >= 1


def test_cli_file_method_with_custom_options(manifested_layout, tmp_path, capsys):
    layout = manifested_layout
    sim_dir = tmp_path / "similarities"
    _write_perfect_similarities(layout, sim_dir)
    output_path = tmp_path / "report.json"

    code = cli.main(
        [
            "--dataset-root", str(layout.root),
            "--method", "file",
            "--similarities-dir", str(sim_dir),
            "--method-name", "method_a",
            "--top-k", "1,2",
            "--aggregate", "mean",
            "--far-targets", "0.1",
            "--output", str(output_path),
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "method : method_a" in output
    assert "Top-1=1.0000" in output
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["method"] == "method_a"
    assert report["protocol"]["top_k"] == [1, 2]
    assert report["protocol"]["group_aggregation"] == "mean"
    assert report["protocol"]["far_targets"] == [0.1]
    for payload in report["datasets"].values():
        assert payload["metrics"]["group_level"]["top1"] == 1.0
        assert payload["metrics"]["verification"]["auc"] == 1.0


def test_cli_file_requires_similarities_dir(manifested_layout):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--dataset-root", str(manifested_layout.root), "--method", "file"])
    assert exc_info.value.code == 2


def test_cli_mock_rejects_similarities_dir(manifested_layout):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "--dataset-root", str(manifested_layout.root),
                "--method", "mock",
                "--similarities-dir", "unused",
            ]
        )
    assert exc_info.value.code == 2


def test_cli_reports_missing_similarity_file(manifested_layout, tmp_path, capsys):
    code = cli.main(
        [
            "--dataset-root", str(manifested_layout.root),
            "--method", "file",
            "--similarities-dir", str(tmp_path / "missing"),
            "--dataset", "FIRE",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "similarity file not found" in captured.err


def test_cli_reports_missing_manifest(tiny_dataset, capsys):
    code = cli.main(["--dataset-root", str(tiny_dataset), "--method", "mock"])
    captured = capsys.readouterr()
    assert code == 1
    assert "manifest not found" in captured.err


def test_cli_rejects_bad_top_k_format(manifested_layout):
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--dataset-root", str(manifested_layout.root), "--top-k", "1,bad"])
    assert exc_info.value.code == 2
