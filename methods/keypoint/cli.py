"""关键点匹配方法命令行入口。

子命令：
  extract  预计算描述子缓存（可反复运行，已有缓存跳过）
  score    计算查询图 × 参考图的相似度矩阵，写出 evaluation 标准 NPZ 文件
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from evaluation.data import load_evaluation_split
from evaluation.similarity import write_similarity_npz
from preprocess.common.paths import DatasetLayout

from .data import DEFAULT_VARIANT
from .descriptors import DescriptorConfig, extract_dataset_descriptors
from .matching import MatchConfig
from .method import KeypointSimilarityMethod

DATASETS = ("FIRE", "Vistel")
SCORE_KEYS = ("score_raw", "score_norm", "n_matches", "n_inliers")


def _add_extract_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", default=None, help="数据集根目录，默认按仓库约定或 FUNDUS_DATASET_ROOT")
    parser.add_argument("--method", choices=("m1", "m2"), default="m1", help="m1=SIFT 关键点；m2=血管骨架关键点")
    parser.add_argument("--variant", default=DEFAULT_VARIANT, help="关键点预处理 variant 名称")
    parser.add_argument("--nfeatures", type=int, default=1200, help="SIFT 最多关键点数")
    parser.add_argument("--contrast", type=float, default=0.02, help="SIFT contrastThreshold")
    parser.add_argument("--desc-size", type=float, default=28.0, help="M2 固定关键点的描述子 patch 尺寸")
    parser.add_argument("--include-endpoints", action="store_true", help="M2 同时使用骨架端点")
    parser.add_argument("--fire-percentile", type=float, default=90.0, help="M2 FIRE 血管ness 阈值百分位")
    parser.add_argument("--fire-scale", type=int, default=512, help="M2 FIRE 血管分割工作边长")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m methods.keypoint",
        description="关键点匹配方法（M1 SIFT / M2 血管骨架关键点）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract", help="预计算关键点描述子缓存")
    _add_extract_options(extract_parser)
    extract_parser.add_argument("--dataset", choices=("all", "FIRE", "Vistel"), default="all")
    extract_parser.add_argument("--source-split", choices=("all", "reference", "test"), default="all")
    extract_parser.add_argument("--limit", type=int, default=0, help="只处理前 N 张（0 表示全部）")

    score_parser = subparsers.add_parser("score", help="计算相似度并写出 evaluation NPZ 文件")
    _add_extract_options(score_parser)
    score_parser.add_argument("--dataset", choices=("all", "FIRE", "Vistel"), default="all")
    score_parser.add_argument("--similarities-dir", required=True, help="输出相似度 NPZ 的目录（每个数据集一个 <dataset>.npz）")
    score_parser.add_argument("--method-name", default=None, help="写入报告的方法名，默认 keypoint_<method>")
    score_parser.add_argument("--identity", choices=("manifest", "eye"), default="manifest", help="需与 evaluation 的 --identity 一致")
    score_parser.add_argument("--gallery", choices=("full", "dedup"), default="full", help="需与 evaluation 的 --gallery 一致")
    score_parser.add_argument("--ratio", type=float, default=0.8, help="Lowe ratio test 阈值")
    score_parser.add_argument("--min-sim", type=float, default=0.0, help="匹配余弦相似度下限")
    score_parser.add_argument("--no-mutual", action="store_true", help="关闭互为最近邻检查")
    score_parser.add_argument("--max-matches", type=int, default=500, help="每对图最多匹配点数")
    score_parser.add_argument("--min-matches", type=int, default=8, help="RANSAC 最少匹配数")
    score_parser.add_argument("--reproj", type=float, default=4.0, help="RANSAC 重投影阈值（像素）")
    return parser


def _selected_datasets(choice: str) -> tuple[str, ...]:
    return DATASETS if choice == "all" else (choice,)


def _descriptor_config(args: argparse.Namespace) -> DescriptorConfig:
    return DescriptorConfig(
        method=args.method,
        variant=args.variant,
        nfeatures=args.nfeatures,
        contrast=args.contrast,
        desc_size=args.desc_size,
        include_endpoints=args.include_endpoints,
        fire_percentile=args.fire_percentile,
        fire_scale=args.fire_scale,
    )


def _match_config(args: argparse.Namespace) -> MatchConfig:
    return MatchConfig(
        ratio=args.ratio,
        min_sim=args.min_sim,
        mutual=not args.no_mutual,
        max_matches=args.max_matches,
        min_matches=args.min_matches,
        reproj=args.reproj,
    )


def _run_extract(args: argparse.Namespace, layout: DatasetLayout, config: DescriptorConfig) -> int:
    for dataset in _selected_datasets(args.dataset):
        stats = extract_dataset_descriptors(
            layout,
            dataset,
            config,
            source_split=args.source_split,
            limit=args.limit,
            progress=print,
        )
        print(
            f"{dataset}: total={stats['total']} extracted={stats['extracted']} "
            f"cached={stats['cached']}"
        )
    return 0


def _run_score(args: argparse.Namespace, layout: DatasetLayout, config: DescriptorConfig) -> int:
    method_name = args.method_name or f"keypoint_{args.method}"
    similarities_dir = Path(args.similarities_dir)
    similarities_dir.mkdir(parents=True, exist_ok=True)
    detail_dir = layout.processed_dir / "keypoint" / "scores" / config.variant
    detail_dir.mkdir(parents=True, exist_ok=True)

    selected = _selected_datasets(args.dataset)
    if "FIRE" in selected and args.identity == "manifest" and args.gallery == "full":
        print(
            "warning: FIRE has duplicate images across pair IDs; use "
            "--identity eye --gallery dedup for meaningful metrics",
            file=sys.stderr,
        )
    for dataset in selected:
        split = load_evaluation_split(
            layout, dataset, identity=args.identity, gallery=args.gallery
        )
        method = KeypointSimilarityMethod(
            config,
            match_config=_match_config(args),
            layout=layout,
            name=method_name,
            progress=print,
        )
        matrices = method.score_matrices(split.queries, split.references)
        query_ids = [sample.image_id for sample in split.queries]
        reference_ids = [sample.image_id for sample in split.references]
        write_similarity_npz(
            similarities_dir / f"{dataset}.npz",
            query_ids,
            reference_ids,
            matrices["score_norm"].astype(np.float64),
        )
        detail_path = detail_dir / f"{dataset}_{method_name}.npz"
        with detail_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                query_ids=np.asarray(query_ids, dtype=str),
                reference_ids=np.asarray(reference_ids, dtype=str),
                **{key: matrices[key].astype(np.float32) for key in SCORE_KEYS},
            )
        print(
            f"{dataset}: queries={len(query_ids)} references={len(reference_ids)} "
            f"similarity={similarities_dir / f'{dataset}.npz'} details={detail_path}"
        )

    print(
        "next: python -m evaluation --method file "
        f"--similarities-dir {similarities_dir} --method-name {method_name} "
        f"--dataset {args.dataset} --identity {args.identity} --gallery {args.gallery}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _descriptor_config(args)
        layout = DatasetLayout.from_env(args.dataset_root)
        if args.command == "extract":
            return _run_extract(args, layout, config)
        return _run_score(args, layout, config)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
