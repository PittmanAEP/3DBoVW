#!/usr/bin/env python
"""Compare variability among codebooks saved with identical parameters."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import step2CodebookCompareFcts as compareFct
import step2ClassificationHelperFcts as classFct


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare codebook variability across runs with the same parameters."
    )
    p.add_argument(
        "--codebook-dir",
        type=Path,
        required=True,
        help="Folder containing codebookFiles (or the codebookFiles folder itself).",
    )
    p.add_argument(
        "--basename",
        type=str,
        default=None,
        help="Parameter basename (no .joblib suffix). Auto-discovers all versioned matches.",
    )
    p.add_argument(
        "--codebooks",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit list of codebook .joblib paths (overrides --basename discovery).",
    )
    p.add_argument(
        "--features",
        type=Path,
        default=None,
        help="Path to allImagesCellFeatureDict.joblib for downstream comparison.",
    )
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output folder for CSV summaries and plots.",
    )
    p.add_argument(
        "--user-inputs-json",
        type=Path,
        default=None,
        help="JSON with lassoAlpha, pooling, etc. Defaults to user_inputs_classification.json.",
    )
    p.add_argument(
        "--lasso-alpha",
        type=float,
        default=None,
        help="Override lasso alpha for sparse coding (default from JSON or 1.0).",
    )
    p.add_argument(
        "--pooling",
        choices=["sum", "max"],
        default=None,
        help="Pooling method for frequency vectors (default from JSON or sum).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=5000,
        help="Batch size for sparse encoding.",
    )
    p.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of images for downstream comparison.",
    )
    return p.parse_args()


def resolve_codebook_dir(path: Path) -> Path:
    path = path.expanduser()
    if path.name == "codebookFiles":
        return path
    candidate = path / "codebookFiles"
    if candidate.is_dir():
        return candidate
    if path.is_dir():
        return path
    raise SystemExit(f"Not a directory: {path}")


def discover_codebooks(codebook_dir: Path, basename: str | None, explicit: list[Path] | None) -> list[Path]:
    if explicit:
        paths = []
        for p in explicit:
            p = p.expanduser()
            if not p.is_file():
                p = codebook_dir / p
            if not p.is_file():
                raise SystemExit(f"Codebook not found: {p}")
            paths.append(p)
        return paths

    if not basename:
        raise SystemExit("Provide --basename or --codebooks.")

    matches = classFct.list_matching_codebooks(codebook_dir, basename)
    if len(matches) < 2:
        raise SystemExit(
            f"Need at least 2 matching codebooks for basename '{basename}' in {codebook_dir}. "
            f"Found: {[p.name for p in matches]}"
        )
    return matches


def load_user_params(args: argparse.Namespace) -> tuple[float, str]:
    defaults = {"lassoAlpha": 1.0, "pooling": "sum"}
    script_dir = Path(__file__).resolve().parent
    json_path = args.user_inputs_json or (script_dir / "user_inputs_classification.json")
    if json_path.is_file():
        data = json.loads(json_path.read_text())
        defaults.update({k: data[k] for k in defaults if k in data})

    lasso_alpha = args.lasso_alpha if args.lasso_alpha is not None else defaults["lassoAlpha"]
    pooling = args.pooling if args.pooling is not None else defaults["pooling"]
    return lasso_alpha, pooling


def print_summary_table(summary_df) -> None:
    cols = [
        "codebook_a",
        "codebook_b",
        "mean_matched_cosine",
        "min_matched_cosine",
        "subspace_angle_deg",
        "mutual_coherence_a",
        "mutual_coherence_b",
    ]
    downstream_cols = [
        "mean_freq_pearson",
        "min_freq_pearson",
        "usage_pearson",
        "usage_jsd",
    ]
    for c in downstream_cols:
        if c in summary_df.columns:
            cols.append(c)

    display = summary_df[cols].copy()
    for col in display.columns:
        if display[col].dtype.kind == "f":
            display[col] = display[col].map(lambda x: f"{x:.4f}" if x == x else "nan")
    print("\nCodebook comparison summary:")
    print(display.to_string(index=False))
    print()


def main() -> None:
    args = parse_args()
    codebook_dir = resolve_codebook_dir(args.codebook_dir)
    paths = discover_codebooks(codebook_dir, args.basename, args.codebooks)
    lasso_alpha, pooling = load_user_params(args)

    print(f"Found {len(paths)} codebooks:")
    for p in paths:
        mtime = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"  {p.name}  (modified {mtime})")

    feature_dict = None
    image_names = None
    if args.features is not None:
        feature_path = args.features.expanduser()
        if not feature_path.is_file():
            raise SystemExit(f"Feature savepoint not found: {feature_path}")
        print(f"\nLoading features from {feature_path.name} ...")
        feature_dict = compareFct.load_feature_dict(feature_path)
        image_names = sorted(feature_dict.keys())
        if args.max_images is not None:
            image_names = image_names[: args.max_images]
        print(f"Using {len(image_names)} images for downstream comparison.")
    else:
        print("\nWarning: --features not provided; running atom-level comparison only.")

    print(f"\nSparse coding params: lasso_alpha={lasso_alpha}, pooling={pooling}")
    print(f"Writing outputs to {args.output} ...\n")

    summary_df = compareFct.run_full_comparison(
        paths=paths,
        output_dir=args.output,
        feature_dict=feature_dict,
        lasso_alpha=lasso_alpha,
        pooling=pooling,
        batch_size=args.batch_size,
        image_names=image_names,
    )[0]
    print_summary_table(summary_df)
    print(f"Done. Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
