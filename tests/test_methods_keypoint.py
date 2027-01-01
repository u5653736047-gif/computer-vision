from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")

pytest.importorskip("skimage")

from evaluation.data import load_evaluation_split  # noqa: E402
from evaluation.runner import evaluate_dataset  # noqa: E402
from methods.keypoint import cli as keypoint_cli  # noqa: E402
from methods.keypoint.data import load_processed_sample  # noqa: E402
from methods.keypoint.descriptors import (  # noqa: E402
    DescriptorConfig,
    descriptors_dir,
    extract_descriptors_for_sample,
    rootsift,
    skeleton_keypoints,
)
from methods.keypoint.matching import match_descriptors, score_pair  # noqa: E402
from methods.keypoint.method import KeypointSimilarityMethod  # noqa: E402


def _unit_descriptors(count, seed, dim=128):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(count, dim)).astype(np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return values


def _prepare_keypoint_variant(layout, keypoint_script, long_side=128):
    code = keypoint_script.main(
        ["--dataset-root", str(layout.root), "--long-side", str(long_side)]
    )
    assert code == 0
    return keypoint_script.build_variant_name(long_side, 2.0, 8, 16)


def test_rootsift_normalizes_rows_and_handles_empty():
    values = np.abs(np.random.default_rng(0).normal(size=(4, 128))).astype(np.float32)
    transformed = rootsift(values)
    assert transformed.shape == (4, 128)
    np.testing.assert_allclose(np.linalg.norm(transformed, axis=1), 1.0, atol=1e-5)
    assert rootsift(None).shape == (0, 128)
    assert rootsift(np.zeros((0, 128), np.float32)).shape == (0, 128)


def test_match_descriptors_recovers_similarity_transform_inliers():
    rng = np.random.default_rng(1)
    n_match = 12
    ref_desc = _unit_descriptors(30, 2)
    ref_xy = rng.uniform(60.0, 440.0, size=(30, 2)).astype(np.float32)
    ref_pts = np.column_stack(
        [ref_xy, np.full(30, 10.0, np.float32), np.zeros(30, np.float32)]
    ).astype(np.float32)

    query_desc = ref_desc[:n_match].copy()
    theta = np.deg2rad(15.0)
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32
    )
    query_xy = ref_xy[:n_match] @ rotation.T * 1.05 + np.array([20.0, -10.0], np.float32)
    query_pts = np.column_stack(
        [query_xy, np.full(n_match, 10.0, np.float32), np.zeros(n_match, np.float32)]
    ).astype(np.float32)

    stats = match_descriptors(query_desc, ref_desc, query_pts, ref_pts)
    assert stats["n_matches"] == n_match
    assert stats["n_inliers"] >= n_match - 1

    pair = score_pair(query_desc, ref_desc, query_pts, ref_pts)
    assert pair["score_raw"] == stats["n_inliers"]
    assert pair["score_norm"] == pytest.approx(stats["n_inliers"] / n_match, abs=1e-4)
    assert pair["inlier_ratio"] > 0.9


def test_match_descriptors_scores_unrelated_images_low():
    query_desc = _unit_descriptors(12, 101)
    ref_desc = _unit_descriptors(30, 202)
    query_pts = np.column_stack(
        [
            np.random.default_rng(5).uniform(60, 440, size=(12, 2)).astype(np.float32),
            np.full(12, 10.0, np.float32),
            np.zeros(12, np.float32),
        ]
    ).astype(np.float32)
    ref_pts = np.column_stack(
        [
            np.random.default_rng(6).uniform(60, 440, size=(30, 2)).astype(np.float32),
            np.full(30, 10.0, np.float32),
            np.zeros(30, np.float32),
        ]
    ).astype(np.float32)
    stats = match_descriptors(query_desc, ref_desc, query_pts, ref_pts)
    assert stats["n_inliers"] <= 2
    assert stats["n_inliers"] < 12


def test_skeleton_keypoints_finds_crossing_center():
    vessel = np.zeros((128, 128), np.uint8)
    vessel[64, 10:118] = 255
    vessel[10:118, 64] = 255
    mask = np.full((128, 128), 255, np.uint8)
    points, _ = skeleton_keypoints(vessel, mask)
    assert len(points) >= 1
    distances = np.linalg.norm(points - np.array([64.0, 64.0], np.float32), axis=1)
    assert distances.min() <= 2.5


def test_load_processed_samples_use_preprocess_outputs(manifested_layout, keypoint_script):
    layout = manifested_layout
    variant = _prepare_keypoint_variant(layout, keypoint_script)

    fire = load_processed_sample(layout, "FIRE", "reference", "A01_1", variant=variant)
    assert fire.image.shape == fire.mask.shape
    assert fire.vessel is None
    assert fire.meta["output_width"] == fire.image.shape[1]
    assert fire.meta["output_height"] == fire.image.shape[0]

    vessel_path = layout.vistel_vessel("reference", "vistel001_left_1")
    vistel = load_processed_sample(
        layout,
        "Vistel",
        "reference",
        "vistel001_left_1",
        vessel_path=vessel_path,
        variant=variant,
    )
    assert vistel.vessel is not None
    assert vistel.vessel.shape == vistel.image.shape
    assert set(np.unique(vistel.vessel)).issubset({0, 255})


def test_keypoint_method_pipeline_with_unified_evaluation(
    manifested_layout, keypoint_script
):
    layout = manifested_layout
    variant = _prepare_keypoint_variant(layout, keypoint_script)
    config = DescriptorConfig(method="m1", variant=variant, nfeatures=200)

    split = load_evaluation_split(layout, "FIRE")
    method = KeypointSimilarityMethod(config, layout=layout)
    scores = method.similarity(split.queries, split.references)
    assert scores.shape == (2, 3)
    assert np.isfinite(scores).all()

    cache_dir = descriptors_dir(layout, "FIRE", config)
    assert (cache_dir / "A01_2.npz").is_file()
    with np.load(cache_dir / "A01_2.npz") as data:
        assert data["pts"].ndim == 2 and data["pts"].shape[1] == 4
        assert data["desc"].ndim == 2 and data["desc"].shape[1] == 128

    payload = evaluate_dataset(layout, "FIRE", method)
    assert payload["counts"]["queries"] == 2
    assert payload["counts"]["references"] == 3
    assert set(payload["metrics"]) == {"group_level", "image_level", "verification"}


def test_m2_extraction_runs_on_fire_and_vistel(manifested_layout, keypoint_script):
    layout = manifested_layout
    variant = _prepare_keypoint_variant(layout, keypoint_script)
    config = DescriptorConfig(method="m2", variant=variant, fire_scale=128)

    fire = extract_descriptors_for_sample(
        layout,
        dataset="FIRE",
        source_split="reference",
        image_id="A01_1",
        config=config,
    )
    assert fire.pts.shape[1] == 4
    assert fire.desc.shape == (len(fire.pts), 128)
    assert fire.n_junction == len(fire.pts) or fire.n_junction >= len(fire.pts)

    vistel = extract_descriptors_for_sample(
        layout,
        dataset="Vistel",
        source_split="test",
        image_id="vistel001_left_0",
        vessel_path=layout.vistel_vessel("test", "vistel001_left_0"),
        config=config,
    )
    assert vistel.pts.shape[1] == 4
    assert vistel.desc.shape == (len(vistel.pts), 128)


def test_keypoint_cli_extract_and_score(manifested_layout, keypoint_script, tmp_path, capsys):
    layout = manifested_layout
    variant = _prepare_keypoint_variant(layout, keypoint_script)
    sim_dir = tmp_path / "similarities"

    code = keypoint_cli.main(
        [
            "extract",
            "--dataset-root",
            str(layout.root),
            "--method",
            "m1",
            "--variant",
            variant,
            "--dataset",
            "FIRE",
            "--source-split",
            "reference",
            "--limit",
            "1",
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "extracted=1" in output

    code = keypoint_cli.main(
        [
            "score",
            "--dataset-root",
            str(layout.root),
            "--method",
            "m1",
            "--variant",
            variant,
            "--dataset",
            "FIRE",
            "--similarities-dir",
            str(sim_dir),
            "--method-name",
            "keypoint_m1",
        ]
    )
    output = capsys.readouterr().out
    assert code == 0
    assert "python -m evaluation" in output
    similarity_file = sim_dir / "FIRE.npz"
    assert similarity_file.is_file()
    with np.load(similarity_file) as data:
        assert data["query_ids"].tolist() == ["A01_2", "A02_2"]
        assert data["reference_ids"].tolist() == ["A01_1", "A02_1", "A03_1"]
        assert data["scores"].shape == (2, 3)
    detail = layout.processed_dir / "keypoint" / "scores" / variant / "FIRE_keypoint_m1.npz"
    assert detail.is_file()
