#!/usr/bin/env python3
"""Replicate the synthetic lead-lag experiment with K-means variants.

The script follows the synthetic setup in the lead-lag paper at a small scale:
six lagged time series are generated from one or two latent factors, subsequences
are extracted with a sliding window, and K-means clustering is used to recover
pairwise lead-lag relationships.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/.matplotlib").resolve()))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class ExperimentConfig:
    n_series: int = 6
    length: int = 100
    subseq_length: int = 50
    shift: int = 1
    lags: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    noise_sigma: float = 0.2
    voting_threshold: int = 6
    runs: int = 100


def generate_synthetic_data(k_factors: int, cfg: ExperimentConfig, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate lagged factor data and its ground-truth lead-lag matrix."""
    rng = np.random.default_rng(seed)
    max_lag = max(cfg.lags)
    # Store factor values on the theoretical time grid -max_lag, ..., T-1.
    # A theoretical factor value f[tau] is stored at factors[:, tau + factor_offset].
    # Therefore X_i[t] = f[t - lag_i] + noise is implemented by the slice below.
    factor_offset = max_lag
    factor_length = cfg.length + max_lag
    factors = rng.normal(size=(k_factors, factor_length))

    if k_factors == 1:
        memberships = np.zeros(cfg.n_series, dtype=int)
    elif k_factors == 2:
        memberships = np.array([0, 0, 0, 1, 1, 1], dtype=int)
    else:
        raise ValueError("This replication script supports k_factors=1 or k_factors=2.")

    data = np.zeros((cfg.n_series, cfg.length), dtype=float)
    for i, lag in enumerate(cfg.lags):
        factor = factors[memberships[i]]
        shifted = factor[factor_offset - lag : factor_offset - lag + cfg.length]
        data[i] = shifted + cfg.noise_sigma * rng.normal(size=cfg.length)

    truth = np.zeros((cfg.n_series, cfg.n_series), dtype=int)
    for i in range(cfg.n_series):
        for j in range(cfg.n_series):
            if i != j and memberships[i] == memberships[j]:
                truth[i, j] = cfg.lags[j] - cfg.lags[i]
    return data, truth, memberships


def extract_subsequences(data: np.ndarray, cfg: ExperimentConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    series_ids: list[int] = []
    starts: list[int] = []
    for i in range(data.shape[0]):
        for start in range(0, cfg.length - cfg.subseq_length + 1, cfg.shift):
            rows.append(data[i, start : start + cfg.subseq_length])
            series_ids.append(i)
            starts.append(start)
    return np.vstack(rows), np.array(series_ids), np.array(starts)


def mode_with_tie_break(values: list[int]) -> int:
    counts = Counter(values)
    return min(counts, key=lambda x: (-counts[x], abs(x), x))


def vanilla_kmeans_plus_plus_centers(data: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    """Initialize centers with the vanilla K-means++ Algorithm 1 logic.

    Scikit-learn's built-in `init="k-means++"` uses a greedy variant by default.
    This helper follows the paper-style D(x)^2 sampling more literally:
    choose one center uniformly, then repeatedly sample the next center with
    probability proportional to its squared distance from the nearest center.
    """
    rng = np.random.default_rng(seed)
    n_samples = data.shape[0]
    first_idx = int(rng.integers(n_samples))
    center_indices = [first_idx]

    closest_dist_sq = np.sum((data - data[first_idx]) ** 2, axis=1)
    for _ in range(1, n_clusters):
        total = float(np.sum(closest_dist_sq))
        if total == 0.0:
            remaining = np.setdiff1d(np.arange(n_samples), np.array(center_indices), assume_unique=False)
            next_idx = int(rng.choice(remaining)) if remaining.size else int(rng.integers(n_samples))
        else:
            probabilities = closest_dist_sq / total
            next_idx = int(rng.choice(n_samples, p=probabilities))

        center_indices.append(next_idx)
        new_dist_sq = np.sum((data - data[next_idx]) ** 2, axis=1)
        closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)

    return data[np.array(center_indices)].copy()


def estimate_lead_lag(
    labels: np.ndarray,
    series_ids: np.ndarray,
    starts: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray]:
    gamma = np.zeros((cfg.n_series, cfg.n_series), dtype=int)
    votes = np.zeros((cfg.n_series, cfg.n_series), dtype=int)

    for i in range(cfg.n_series):
        for j in range(i + 1, cfg.n_series):
            diffs: list[int] = []
            for cluster_id in np.unique(labels):
                mask = labels == cluster_id
                starts_i = starts[mask & (series_ids == i)]
                starts_j = starts[mask & (series_ids == j)]
                for start_i in starts_i:
                    for start_j in starts_j:
                        diffs.append(int(start_j - start_i))

            votes[i, j] = votes[j, i] = len(diffs)
            if len(diffs) >= cfg.voting_threshold:
                estimate = mode_with_tie_break(diffs)
                gamma[i, j] = estimate
                gamma[j, i] = -estimate

    return gamma, votes


def run_one(k_factors: int, method: str, cfg: ExperimentConfig, seed: int) -> dict[str, float | int | str | np.ndarray]:
    data, truth, memberships = generate_synthetic_data(k_factors, cfg, seed)
    universe, series_ids, starts = extract_subsequences(data, cfg)
    n_clusters = (cfg.length - cfg.subseq_length + 1) * k_factors

    init: str | np.ndarray
    if method == "kmeans++":
        init = vanilla_kmeans_plus_plus_centers(universe, n_clusters, seed)
    else:
        init = "random"
    model = KMeans(
        n_clusters=n_clusters,
        init=init,
        n_init=1,
        max_iter=300,
        random_state=seed,
    )
    labels = model.fit_predict(universe)
    estimate, votes = estimate_lead_lag(labels, series_ids, starts, cfg)

    pair_mask = np.triu(np.ones_like(truth, dtype=bool), k=1)
    within_mask = pair_mask & (memberships[:, None] == memberships[None, :])
    cross_mask = pair_mask & (memberships[:, None] != memberships[None, :])

    pair_errors = estimate[pair_mask] - truth[pair_mask]
    within_errors = estimate[within_mask] - truth[within_mask]

    result: dict[str, float | int | str | np.ndarray] = {
        "k_factors": k_factors,
        "method": method,
        "seed": seed,
        "mse_all_pairs": float(np.mean(pair_errors**2)),
        "pair_accuracy": float(np.mean(pair_errors == 0)),
        "within_mse": float(np.mean(within_errors**2)) if within_errors.size else np.nan,
        "within_accuracy": float(np.mean(within_errors == 0)) if within_errors.size else np.nan,
        "exact_matrix_recovery": int(np.all(estimate == truth)),
        "false_positive_cross_pairs": int(np.sum(estimate[cross_mask] != 0)) if cross_mask.any() else 0,
        "truth": truth,
        "estimate": estimate,
        "votes": votes,
    }
    return result


def plot_average_voting_matrices(average_votes: dict[tuple[int, str], np.ndarray], path: Path) -> None:
    settings = [
        (1, "kmeans"),
        (1, "kmeans++"),
        (2, "kmeans"),
        (2, "kmeans++"),
    ]
    max_vote = max(float(np.max(matrix)) for matrix in average_votes.values())
    vmax = max(1.0, max_vote)
    font = ImageFont.load_default()
    cell = 44
    label_w = 42
    label_h = 34
    panel_w = label_w + 6 * cell + 16
    panel_h = label_h + 6 * cell + 44
    margin = 28
    title_h = 38
    width = margin * 3 + panel_w * 2
    height = title_h + margin * 3 + panel_h * 2

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((margin, 12), "Average Voting Matrix Across Monte Carlo Runs", fill=(20, 40, 70), font=font)

    def blue(value: float) -> tuple[int, int, int]:
        ratio = min(max(value / vmax, 0.0), 1.0)
        base = 245 - int(185 * ratio)
        return (base, base + int(15 * (1 - ratio)), 255)

    for idx, (k_factors, method) in enumerate(settings):
        row = idx // 2
        col = idx % 2
        x0 = margin + col * (panel_w + margin)
        y0 = title_h + margin + row * (panel_h + margin)
        matrix = average_votes[(k_factors, method)]

        draw.text((x0, y0), f"k={k_factors}, {method}", fill=(0, 0, 0), font=font)
        grid_x = x0 + label_w
        grid_y = y0 + label_h

        for j in range(6):
            draw.text((grid_x + j * cell + 10, grid_y - 22), f"TS{j + 1}", fill=(0, 0, 0), font=font)
        for i in range(6):
            draw.text((x0 + 6, grid_y + i * cell + 15), f"TS{i + 1}", fill=(0, 0, 0), font=font)

        for i in range(6):
            for j in range(6):
                value = float(matrix[i, j])
                x1 = grid_x + j * cell
                y1 = grid_y + i * cell
                draw.rectangle([x1, y1, x1 + cell, y1 + cell], fill=blue(value), outline=(120, 120, 120))
                draw.text((x1 + 11, y1 + 16), f"{value:.1f}", fill=(0, 0, 0), font=font)

    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument("--subseq-length", type=int, default=50)
    parser.add_argument("--shift", type=int, default=1)
    parser.add_argument("--noise-sigma", type=float, default=0.2)
    parser.add_argument("--voting-threshold", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--seed", type=int, default=0, help="Base random seed. Change this to generate new data.")
    args = parser.parse_args()

    cfg = ExperimentConfig(
        length=args.length,
        subseq_length=args.subseq_length,
        shift=args.shift,
        noise_sigma=args.noise_sigma,
        voting_threshold=args.voting_threshold,
        runs=args.runs,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, float | int | str]] = []
    vote_sums: dict[tuple[int, str], np.ndarray] = {}
    for k_factors in (1, 2):
        for method in ("kmeans", "kmeans++"):
            for run in range(cfg.runs):
                seed = args.seed + 10_000 * k_factors + run
                result = run_one(k_factors, method, cfg, seed)
                key = (k_factors, method)
                if key not in vote_sums:
                    vote_sums[key] = np.zeros_like(result["votes"], dtype=float)
                vote_sums[key] += result["votes"]
                records.append({key: value for key, value in result.items() if not isinstance(value, np.ndarray)})

    results = pd.DataFrame(records)
    summary = (
        results.groupby(["k_factors", "method"], as_index=False)
        .agg(
            mse_all_pairs_mean=("mse_all_pairs", "mean"),
            mse_all_pairs_std=("mse_all_pairs", "std"),
            pair_accuracy_mean=("pair_accuracy", "mean"),
            within_mse_mean=("within_mse", "mean"),
            within_accuracy_mean=("within_accuracy", "mean"),
            exact_recovery_rate=("exact_matrix_recovery", "mean"),
            false_positive_cross_pairs_mean=("false_positive_cross_pairs", "mean"),
        )
        .sort_values(["k_factors", "method"])
    )

    summary.to_csv(output_dir / "summary.csv", index=False)

    average_votes = {key: value / cfg.runs for key, value in vote_sums.items()}
    plot_average_voting_matrices(average_votes, output_dir / "average_voting_matrix.png")


if __name__ == "__main__":
    main()
