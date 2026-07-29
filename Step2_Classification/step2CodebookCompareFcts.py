"""Compare codebook variability across runs with identical parameters."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


@contextmanager
def _suppress_sklearn_warnings():
    import warnings
    from sklearn.exceptions import ConvergenceWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.filterwarnings(
            "ignore",
            message="Objective did not converge",
            category=ConvergenceWarning,
        )
        yield


def load_codebook(path: Path | str) -> np.ndarray:
    import joblib

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Codebook not found: {path}")
    codebook = joblib.load(path)
    if not isinstance(codebook, np.ndarray):
        raise TypeError(f"Expected ndarray in {path.name}, got {type(codebook).__name__}")
    if codebook.ndim != 2:
        raise ValueError(f"Expected 2D codebook (K, F), got shape {codebook.shape}")
    return np.ascontiguousarray(codebook, dtype=float)


def load_feature_dict(path: Path | str) -> dict:
    import joblib

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature savepoint not found: {path}")
    feature_dict = joblib.load(path)
    if not isinstance(feature_dict, dict):
        raise TypeError(f"Expected dict in {path.name}, got {type(feature_dict).__name__}")
    return feature_dict


def normalize_atoms(sparse_dictionary: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(sparse_dictionary, axis=1, keepdims=True) + 1e-12
    return sparse_dictionary / norms


def atom_cosine_similarity(sparse_dictionary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-normalized atoms and within-codebook cosine Gram matrix."""
    d_unit = normalize_atoms(sparse_dictionary)
    gram = d_unit @ d_unit.T
    np.fill_diagonal(gram, 1.0)
    return d_unit, gram


def redundancy_stats(gram: np.ndarray) -> dict[str, float]:
    k = gram.shape[0]
    off = np.abs(gram.copy())
    off[np.eye(k, dtype=bool)] = 0.0
    return {
        "mutual_coherence": float(off.max()),
        "p95": float(np.percentile(off, 95)),
        "p99": float(np.percentile(off, 99)),
        "mean_offdiag": float(off.sum() / (k * (k - 1))),
    }


def cross_similarity_matrix(d_a: np.ndarray, d_b: np.ndarray) -> np.ndarray:
    """Cosine similarity between atoms in A and B. Shape (K_a, K_b)."""
    a_unit = normalize_atoms(d_a)
    b_unit = normalize_atoms(d_b)
    return a_unit @ b_unit.T


def align_codebooks(
    d_a: np.ndarray,
    d_b: np.ndarray,
    use_abs: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Align codebook B to A via Hungarian matching on cosine cost.

    Returns
    -------
    perm : (K,) int array where perm[j] is the atom index in A matched to atom j in B.
    matched_cosines : (K,) signed cosine similarities for each matched pair (A[perm[j]], B[j]).
    """
    from scipy.optimize import linear_sum_assignment

    if d_a.shape[1] != d_b.shape[1]:
        raise ValueError(f"Feature dims must match: {d_a.shape[1]} vs {d_b.shape[1]}")
    k_a, k_b = d_a.shape[0], d_b.shape[0]
    if k_a != k_b:
        raise ValueError(f"Dictionary sizes must match for alignment: {k_a} vs {k_b}")

    cross = cross_similarity_matrix(d_a, d_b)
    cost = 1.0 - np.abs(cross) if use_abs else 1.0 - cross
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.empty(k_b, dtype=int)
    perm[col_ind] = row_ind
    matched_cosines = cross[row_ind, col_ind]
    return perm, matched_cosines


def subspace_angle_degrees(d_a: np.ndarray, d_b: np.ndarray) -> float:
    """Largest principal angle (degrees) between row-spaces of two codebooks."""
    from scipy.linalg import subspace_angles

    a_unit = normalize_atoms(d_a)
    b_unit = normalize_atoms(d_b)
    angles = subspace_angles(a_unit.T, b_unit.T)
    return float(np.degrees(angles.max()))


def atom_level_summary(d_a: np.ndarray, d_b: np.ndarray) -> dict[str, Any]:
    perm, matched = align_codebooks(d_a, d_b)
    abs_matched = np.abs(matched)
    _, gram_a = atom_cosine_similarity(d_a)
    _, gram_b = atom_cosine_similarity(d_b)
    stats_a = redundancy_stats(gram_a)
    stats_b = redundancy_stats(gram_b)
    return {
        "perm_b_to_a": perm,
        "matched_cosines": matched,
        "mean_matched_cosine": float(abs_matched.mean()),
        "median_matched_cosine": float(np.median(abs_matched)),
        "min_matched_cosine": float(abs_matched.min()),
        "max_matched_cosine": float(abs_matched.max()),
        "frac_above_0.90": float((abs_matched >= 0.90).mean()),
        "frac_above_0.95": float((abs_matched >= 0.95).mean()),
        "frac_above_0.99": float((abs_matched >= 0.99).mean()),
        "subspace_angle_deg": subspace_angle_degrees(d_a, d_b),
        "mutual_coherence_a": stats_a["mutual_coherence"],
        "mutual_coherence_b": stats_b["mutual_coherence"],
        "mean_offdiag_a": stats_a["mean_offdiag"],
        "mean_offdiag_b": stats_b["mean_offdiag"],
    }


def apply_perm_to_frequency(freq_b: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Reorder frequency vector columns from codebook B to align with codebook A."""
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(len(perm))
    return freq_b[..., inv_perm]


def sparse_code_features(
    feature_dict: dict,
    codebook: np.ndarray,
    lasso_alpha: float = 1.0,
    pooling: str = "sum",
    batch_size: int = 5000,
    image_names: list[str] | None = None,
    max_iter: int = 5000,
    show_progress: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """
    Sparse-code patches for each image without mutating the input dict.

    Returns per-image sparse codes, frequency vectors, and global word usage.
    """
    from sklearn.decomposition import sparse_encode

    k = codebook.shape[0]
    names = image_names or list(feature_dict.keys())
    sparse_by_image: dict[str, np.ndarray] = {}
    freq_by_image: dict[str, np.ndarray] = {}
    total_usage = np.zeros(k, dtype=float)

    iterator = names
    if show_progress:
        from tqdm import tqdm
        iterator = tqdm(names, desc="Sparse coding images", unit="img")

    with _suppress_sklearn_warnings():
        for image_name in iterator:
            image_data = feature_dict[image_name]
            feature_array = np.asarray(image_data["feature"])
            if feature_array.size == 0:
                continue

            if feature_array.ndim == 1:
                feature_array = feature_array.reshape(1, -1)

            codes_list = []
            for start in range(0, feature_array.shape[0], batch_size):
                end = min(start + batch_size, feature_array.shape[0])
                codes_list.append(
                    sparse_encode(
                        X=feature_array[start:end],
                        dictionary=codebook,
                        algorithm="lasso_cd",
                        alpha=lasso_alpha,
                        max_iter=max_iter,
                        n_jobs=1,
                    )
                )
            sparse_codes = np.vstack(codes_list)

            if pooling == "sum":
                freq = np.sum(np.abs(sparse_codes), axis=0)
            elif pooling == "max":
                freq = np.max(np.abs(sparse_codes), axis=0)
                freq[freq == -np.inf] = 0.0
            else:
                raise ValueError(f"Unknown pooling method: {pooling}")

            sparse_by_image[image_name] = sparse_codes
            freq_by_image[image_name] = freq
            total_usage += np.sum(np.abs(sparse_codes), axis=0)

    return sparse_by_image, freq_by_image, total_usage


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return np.sum(a[mask] * np.log(a[mask] / (b[mask] + eps)))

    return float(0.5 * _kl(p, m) + 0.5 * _kl(q, m))


def compare_word_usage(
    usage_a: np.ndarray,
    usage_b: np.ndarray,
    perm: np.ndarray,
) -> dict[str, float]:
    aligned_b = usage_b[perm]
    total_a = float(usage_a.sum())
    total_b = float(aligned_b.sum())
    if total_a == 0 or total_b == 0:
        pearson = float("nan")
        spearman = float("nan")
    else:
        from scipy.stats import pearsonr, spearmanr

        pearson = float(pearsonr(usage_a, aligned_b)[0])
        spearman = float(spearmanr(usage_a, aligned_b)[0])
    return {
        "usage_pearson": pearson,
        "usage_spearman": spearman,
        "usage_jsd": jensen_shannon_divergence(usage_a, aligned_b),
        "usage_l1": float(np.abs(usage_a / (total_a + 1e-12) - aligned_b / (total_b + 1e-12)).sum()),
    }


def compare_frequency_vectors(
    freq_a: dict[str, np.ndarray],
    freq_b: dict[str, np.ndarray],
    perm: np.ndarray,
    image_names: list[str] | None = None,
) -> "pd.DataFrame":
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr

    names = image_names or sorted(set(freq_a) & set(freq_b))
    rows = []
    for name in names:
        va = freq_a[name]
        vb = apply_perm_to_frequency(freq_b[name], perm)
        norm_a = np.linalg.norm(va) + 1e-12
        norm_b = np.linalg.norm(vb) + 1e-12
        if va.sum() == 0 and vb.sum() == 0:
            pearson = spearman = 1.0
        elif va.std() == 0 or vb.std() == 0:
            pearson = spearman = float("nan")
        else:
            pearson = float(pearsonr(va, vb)[0])
            spearman = float(spearmanr(va, vb)[0])
        rows.append(
            {
                "image": name,
                "pearson": pearson,
                "spearman": spearman,
                "cosine": float(np.dot(va, vb) / (norm_a * norm_b)),
                "l1_distance": float(np.abs(va / (va.sum() + 1e-12) - vb / (vb.sum() + 1e-12)).sum()),
            }
        )
    return pd.DataFrame(rows)


def aggregate_downstream_summary(
    freq_corr_df: "pd.DataFrame",
    usage_metrics: dict[str, float],
    low_corr_threshold: float = 0.9,
) -> dict[str, float]:
    pearson = freq_corr_df["pearson"].dropna()
    spearman = freq_corr_df["spearman"].dropna()
    cosine = freq_corr_df["cosine"].dropna()
    return {
        "mean_freq_pearson": float(pearson.mean()) if len(pearson) else float("nan"),
        "median_freq_pearson": float(pearson.median()) if len(pearson) else float("nan"),
        "min_freq_pearson": float(pearson.min()) if len(pearson) else float("nan"),
        "mean_freq_spearman": float(spearman.mean()) if len(spearman) else float("nan"),
        "mean_freq_cosine": float(cosine.mean()) if len(cosine) else float("nan"),
        "frac_images_below_corr": float((pearson < low_corr_threshold).mean()) if len(pearson) else float("nan"),
        **usage_metrics,
    }


def compare_codebook_pair(
    path_a: Path | str,
    path_b: Path | str,
    feature_dict: dict | None = None,
    lasso_alpha: float = 1.0,
    pooling: str = "sum",
    batch_size: int = 5000,
    image_names: list[str] | None = None,
    downstream_a: tuple[dict[str, np.ndarray], np.ndarray] | None = None,
    downstream_b: tuple[dict[str, np.ndarray], np.ndarray] | None = None,
    show_progress: bool = False,
) -> dict[str, Any]:
    path_a = Path(path_a)
    path_b = Path(path_b)
    d_a = load_codebook(path_a)
    d_b = load_codebook(path_b)
    atom = atom_level_summary(d_a, d_b)
    result: dict[str, Any] = {
        "codebook_a": path_a.name,
        "codebook_b": path_b.name,
        "shape_a": d_a.shape,
        "shape_b": d_b.shape,
        **{k: v for k, v in atom.items() if k not in ("perm_b_to_a", "matched_cosines")},
        "perm_b_to_a": atom["perm_b_to_a"],
        "matched_cosines": atom["matched_cosines"],
    }

    if feature_dict is None and downstream_a is None and downstream_b is None:
        return result

    if downstream_a is None:
        _, freq_a, usage_a = sparse_code_features(
            feature_dict, d_a, lasso_alpha=lasso_alpha, pooling=pooling,
            batch_size=batch_size, image_names=image_names, show_progress=show_progress,
        )
    else:
        freq_a, usage_a = downstream_a

    if downstream_b is None:
        _, freq_b, usage_b = sparse_code_features(
            feature_dict, d_b, lasso_alpha=lasso_alpha, pooling=pooling,
            batch_size=batch_size, image_names=image_names, show_progress=show_progress,
        )
    else:
        freq_b, usage_b = downstream_b
    usage_metrics = compare_word_usage(usage_a, usage_b, atom["perm_b_to_a"])
    freq_df = compare_frequency_vectors(freq_a, freq_b, atom["perm_b_to_a"], image_names=image_names)
    downstream = aggregate_downstream_summary(freq_df, usage_metrics)
    result["frequency_correlation_df"] = freq_df
    result["usage_a"] = usage_a
    result["usage_b"] = usage_b
    result.update(downstream)
    return result


def pairwise_codebook_matrix(
    paths: list[Path | str],
    feature_dict: dict | None = None,
    lasso_alpha: float = 1.0,
    pooling: str = "sum",
    batch_size: int = 5000,
    image_names: list[str] | None = None,
) -> "pd.DataFrame":
    import pandas as pd

    paths = [Path(p) for p in paths]
    rows = []
    for path_a, path_b in combinations(paths, 2):
        comp = compare_codebook_pair(
            path_a, path_b,
            feature_dict=feature_dict,
            lasso_alpha=lasso_alpha,
            pooling=pooling,
            batch_size=batch_size,
            image_names=image_names,
        )
        row = {k: v for k, v in comp.items() if not isinstance(v, (np.ndarray, pd.DataFrame))}
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_histogram(
    ax,
    values: np.ndarray,
    xlabel: str,
    title: str,
    max_bins: int = 30,
) -> None:
    """Plot a histogram, including degenerate cases with zero value range."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    ax.set_xlabel(xlabel)
    ax.set_title(title)

    if values.size == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_ylabel("Count")
        return

    vmin, vmax = float(values.min()), float(values.max())
    if np.isclose(vmin, vmax):
        pad = max(abs(vmin) * 0.05, 0.01)
        ax.axvline(vmin, color="C0", linewidth=2)
        ax.set_xlim(vmin - pad, vmax + pad)
        ax.set_ylim(0, 1)
        ax.text(
            0.5,
            0.7,
            f"All {values.size} values = {vmin:.4f}",
            ha="center",
            transform=ax.transAxes,
        )
        ax.set_ylabel("")
        return

    n_bins = min(max_bins, max(2, np.unique(values).size))
    ax.hist(values, bins=n_bins, edgecolor="black", alpha=0.8)
    ax.set_ylabel("Count")


def save_comparison_plots(
    comparison: dict[str, Any],
    output_dir: Path | str,
    label_a: str | None = None,
    label_b: str | None = None,
) -> None:
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label_a = label_a or comparison.get("codebook_a", "A")
    label_b = label_b or comparison.get("codebook_b", "B")
    safe_pair = f"{Path(label_a).stem}_vs_{Path(label_b).stem}"

    matched = np.abs(comparison["matched_cosines"])
    fig, ax = plt.subplots(figsize=(6, 4))
    _plot_histogram(
        ax,
        matched,
        xlabel="|Matched cosine similarity|",
        title=f"Aligned atom similarity\n{label_a} vs {label_b}",
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"matched_cosines_{safe_pair}.png", dpi=150)
    plt.close(fig)

    if "frequency_correlation_df" not in comparison:
        return

    freq_df = comparison["frequency_correlation_df"]
    fig, ax = plt.subplots(figsize=(6, 4))
    _plot_histogram(
        ax,
        freq_df["pearson"].dropna().to_numpy(),
        xlabel="Per-image frequency Pearson r",
        title=f"Downstream frequency stability\n{label_a} vs {label_b}",
    )
    fig.tight_layout()
    fig.savefig(output_dir / f"frequency_correlation_{safe_pair}.png", dpi=150)
    plt.close(fig)

    if "usage_pearson" in comparison:
        # Reconstruct aligned usage scatter from stored metrics is not possible without raw usage;
        # caller should pass usage arrays via save_full_comparison_outputs instead.
        pass


def save_pair_outputs(
    comparison: dict[str, Any],
    output_dir: Path | str,
    usage_a: np.ndarray | None = None,
    usage_b: np.ndarray | None = None,
) -> None:
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label_a = comparison["codebook_a"]
    label_b = comparison["codebook_b"]
    safe_pair = f"{Path(label_a).stem}_vs_{Path(label_b).stem}"

    matched_df = pd.DataFrame(
        {
            "atom_b": np.arange(len(comparison["matched_cosines"])),
            "atom_a_matched": comparison["perm_b_to_a"],
            "matched_cosine": comparison["matched_cosines"],
            "abs_matched_cosine": np.abs(comparison["matched_cosines"]),
        }
    )
    matched_df.to_csv(output_dir / f"matched_cosines_{safe_pair}.csv", index=False)

    if "frequency_correlation_df" in comparison:
        comparison["frequency_correlation_df"].to_csv(
            output_dir / f"frequency_correlation_{safe_pair}.csv", index=False
        )

    if usage_a is not None and usage_b is not None:
        perm = comparison["perm_b_to_a"]
        aligned_b = usage_b[perm]
        usage_df = pd.DataFrame(
            {
                "word_index_a": np.arange(len(usage_a)),
                "usage_a": usage_a,
                "usage_b_aligned": aligned_b,
            }
        )
        usage_df.to_csv(output_dir / f"word_usage_{safe_pair}.csv", index=False)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(usage_a, aligned_b, alpha=0.5, s=12)
        max_val = max(usage_a.max(), aligned_b.max())
        ax.plot([0, max_val], [0, max_val], "k--", lw=1)
        ax.set_xlabel(f"Word usage ({label_a})")
        ax.set_ylabel(f"Aligned word usage ({label_b})")
        ax.set_title("Global word usage (aligned indices)")
        fig.tight_layout()
        fig.savefig(output_dir / f"word_usage_{safe_pair}.png", dpi=150)
        plt.close(fig)

    save_comparison_plots(comparison, output_dir, label_a, label_b)


def encode_all_codebooks(
    paths: list[Path | str],
    feature_dict: dict,
    lasso_alpha: float = 1.0,
    pooling: str = "sum",
    batch_size: int = 5000,
    image_names: list[str] | None = None,
    show_progress: bool = True,
) -> dict[Path, tuple[dict[str, np.ndarray], np.ndarray]]:
    """Sparse-code each codebook once; reuse for all pairwise comparisons."""
    cache: dict[Path, tuple[dict[str, np.ndarray], np.ndarray]] = {}
    for path in paths:
        path = Path(path)
        codebook = load_codebook(path)
        print(f"Sparse coding patches with {path.name} ...")
        _, freq_by_image, usage = sparse_code_features(
            feature_dict,
            codebook,
            lasso_alpha=lasso_alpha,
            pooling=pooling,
            batch_size=batch_size,
            image_names=image_names,
            show_progress=show_progress,
        )
        cache[path] = (freq_by_image, usage)
    return cache


def run_full_comparison(
    paths: list[Path | str],
    output_dir: Path | str,
    feature_dict: dict | None = None,
    lasso_alpha: float = 1.0,
    pooling: str = "sum",
    batch_size: int = 5000,
    image_names: list[str] | None = None,
    save_outputs: bool = True,
    show_progress: bool = True,
) -> "pd.DataFrame":
    import pandas as pd

    output_dir = Path(output_dir)
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in paths]

    downstream_cache = None
    if feature_dict is not None:
        downstream_cache = encode_all_codebooks(
            paths,
            feature_dict,
            lasso_alpha=lasso_alpha,
            pooling=pooling,
            batch_size=batch_size,
            image_names=image_names,
            show_progress=show_progress,
        )

    summary_rows = []
    for path_a, path_b in combinations(paths, 2):
        downstream_a = downstream_cache.get(path_a) if downstream_cache else None
        downstream_b = downstream_cache.get(path_b) if downstream_cache else None
        comp = compare_codebook_pair(
            path_a, path_b,
            feature_dict=feature_dict,
            lasso_alpha=lasso_alpha,
            pooling=pooling,
            batch_size=batch_size,
            image_names=image_names,
            downstream_a=downstream_a,
            downstream_b=downstream_b,
            show_progress=False,
        )

        usage_a = comp.get("usage_a")
        usage_b = comp.get("usage_b")
        if save_outputs:
            save_pair_outputs(comp, output_dir, usage_a=usage_a, usage_b=usage_b)
        skip_keys = {"perm_b_to_a", "matched_cosines", "usage_a", "usage_b"}
        row = {
            k: v for k, v in comp.items()
            if k not in skip_keys and not isinstance(v, (np.ndarray, pd.DataFrame))
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if save_outputs:
        summary_df.to_csv(output_dir / "comparison_summary.csv", index=False)
    return summary_df, downstream_cache
