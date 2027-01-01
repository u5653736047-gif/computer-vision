"""闭集身份识别评测命令行入口。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from preprocess.common.paths import DatasetLayout

from .methods import FileSimilarityMethod, MockSimilarityMethod, SimilarityMethod
from .metrics import MetricConfig
from .runner import evaluate_all, write_report


def _parse_top_k(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("top-k must be comma-separated positive integers") from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("top-k must be comma-separated positive integers")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("top-k must not contain duplicates")
    return values


def _parse_far_targets(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("far-targets must be comma-separated numbers in (0, 1)") from exc
    if not values or any(not (0.0 < value < 1.0) for value in values):
        raise argparse.ArgumentTypeError("far-targets must be comma-separated numbers in (0, 1)")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("far-targets must not contain duplicates")
    return values


def _safe_filename(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", str(text)).strip("._") or "evaluation"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "闭集眼底图像身份识别评测：用 test 图在全部 reference 参考图库中检索同 group_id 的图片。"
        )
    )
    parser.add_argument("--dataset-root", default=None, help="数据集根目录；默认按仓库约定或 FUNDUS_DATASET_ROOT")
    parser.add_argument("--dataset", choices=("all", "FIRE", "Vistel"), default="all")
    parser.add_argument(
        "--identity",
        choices=("manifest", "eye"),
        default="manifest",
        help="身份口径：manifest 直接用 group_id；eye 合并共享字节相同图片的 group_id（FIRE 建议用 eye）",
    )
    parser.add_argument(
        "--gallery",
        choices=("full", "dedup"),
        default="full",
        help="图库口径：full 用全部 reference；dedup 移除与任意测试图字节相同的参考图（FIRE 建议用 dedup）",
    )
    parser.add_argument("--method", choices=("mock", "file"), default="mock", help="mock 用于流程自测；file 读取预计算相似度")
    parser.add_argument("--similarities-dir", default=None, help="--method file 时的相似度文件目录")
    parser.add_argument("--method-name", default=None, help="报告中显示的方法名，默认 mock 或目录名")
    parser.add_argument("--seed", type=int, default=0, help="mock 方法的随机种子")
    parser.add_argument("--top-k", type=_parse_top_k, default=(1, 5, 10))
    parser.add_argument("--aggregate", choices=("max", "mean"), default="max", help="同一 group 多张参考图的聚合方式")
    parser.add_argument("--far-targets", type=_parse_far_targets, default=(0.01, 0.05))
    parser.add_argument("--output", default=None, help="报告 JSON 路径；默认写入 processed/evaluation/<method>.json")
    return parser


def _build_method(args: argparse.Namespace, parser: argparse.ArgumentParser) -> SimilarityMethod:
    if args.method == "mock":
        if args.similarities_dir:
            parser.error("--similarities-dir is only used with --method file")
        return MockSimilarityMethod(seed=args.seed, name=args.method_name or "mock")
    if not args.similarities_dir:
        parser.error("--similarities-dir is required when --method file")
    return FileSimilarityMethod(args.similarities_dir, name=args.method_name)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    method = _build_method(args, parser)

    try:
        metric_config = MetricConfig(
            top_k=args.top_k,
            group_aggregation=args.aggregate,
            far_targets=args.far_targets,
        )
        layout = DatasetLayout.from_env(args.dataset_root)
        datasets = None if args.dataset == "all" else (args.dataset,)
        if (
            (datasets is None or "FIRE" in datasets)
            and args.identity == "manifest"
            and args.gallery == "full"
        ):
            print(
                "warning: FIRE has duplicate images across pair IDs; use "
                "--identity eye --gallery dedup for meaningful metrics",
                file=sys.stderr,
            )
        report = evaluate_all(
            layout,
            method,
            datasets,
            metric_config,
            identity=args.identity,
            gallery=args.gallery,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = (
            layout.processed_dir / "evaluation" / f"{_safe_filename(report['method'])}.json"
        )
    try:
        write_report(report, output_path)
    except OSError as exc:
        print(f"error: cannot write report: {exc}", file=sys.stderr)
        return 1

    print(f"method : {report['method']}")
    for dataset, payload in report["datasets"].items():
        group = payload["metrics"]["group_level"]
        verification = payload["metrics"]["verification"]
        print(
            f"{dataset}: queries={payload['counts']['queries']} "
            f"references={payload['counts']['references']} "
            f"Top-1={group['top1']:.4f} mAP={group['mAP']:.4f} "
            f"AUC={verification['auc']:.4f} EER={verification['eer']:.4f}"
        )
    print(f"report : {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
