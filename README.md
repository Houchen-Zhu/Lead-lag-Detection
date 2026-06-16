# Lead-Lag Synthetic Replication

This repository contains a small replication experiment based on the synthetic data section of *Robust Detection of Lead-Lag Relationships in Lagged Multi-Factor Models*.

The goal is to test whether K-means++ is more stable than standard K-means for clustering subsequence time series and recovering lead-lag relationships.

## What The Script Does

The main script is:

```bash
replicate_synthetic_kmeans.py
```

It performs the following steps:

1. Generates synthetic lagged time series from a lagged factor model.
2. Creates 6 time series with lags `1, 2, 3, 4, 5, 6`.
   Conceptually, each series is generated as `X_i[t] = f[t - lag_i] + noise`, so the factor time grid includes negative times such as `f[-1]` and `f[-2]`.
3. Runs two synthetic experiments:
   - `k = 1`: all 6 time series are driven by one latent factor.
   - `k = 2`: the first 3 time series are driven by one factor, and the last 3 by another factor.
4. Extracts subsequence time series using a sliding window.
5. Clusters the subsequences using:
   - standard K-means with random initialization;
   - K-means++ initialization.
6. Estimates the lead-lag matrix from the relative positions of subsequences in the same cluster.
7. Compares the estimated lead-lag matrix with the ground-truth matrix.
8. Repeats the experiment over multiple random seeds and reports average performance.

## Default Experimental Setup

The default parameters are close to the synthetic experiment in the paper:

| Parameter | Value |
|---|---:|
| Number of time series | 6 |
| Time series length `T` | 100 |
| Subsequence length `q` | 50 |
| Sliding-window shift `s` | 1 |
| Lags | `1, 2, 3, 4, 5, 6` |
| Factor counts | `k = 1`, `k = 2` |
| Voting threshold | 6 |
| Monte Carlo runs | 100 |

With `T = 100`, `q = 50`, and `s = 1`, each time series produces 51 subsequences.

## How To Run

Install the required Python packages:

```bash
pip install numpy pandas scikit-learn pillow
```

Run the default experiment:

```bash
python replicate_synthetic_kmeans.py
```

You can also change the main parameters:

```bash
python replicate_synthetic_kmeans.py \
  --runs 200 \
  --length 100 \
  --subseq-length 50 \
  --shift 1 \
  --noise-sigma 0.2 \
  --voting-threshold 6 \
  --seed 0 \
  --output-dir output
```

To generate a different random synthetic data set, change `--seed`:

```bash
python replicate_synthetic_kmeans.py --seed 123
```

To save a new result folder, change `--output-dir`. If the folder does not exist, the script creates it automatically:

```bash
python replicate_synthetic_kmeans.py \
  --seed 123 \
  --output-dir output_2
```

## Outputs

The script writes results to:

```text
output/
```

The main output files are:

| File | Description |
|---|---|
| `summary.csv` | Average performance of K-means and K-means++ across runs |
| `average_voting_matrix.png` | A single image showing the average voting matrix for each `k` and clustering method |

## Metrics

The script reports several metrics:

- `mse_all_pairs_mean`: mean squared error across all pairwise lead-lag estimates.
- `pair_accuracy_mean`: fraction of pairwise estimates that exactly match the ground truth.
- `within_mse_mean`: mean squared error among pairs driven by the same factor.
- `within_accuracy_mean`: exact recovery accuracy among pairs driven by the same factor.
- `exact_recovery_rate`: fraction of runs where the whole lead-lag matrix is recovered exactly.
- `false_positive_cross_pairs_mean`: average number of false positive lead-lag relationships between time series driven by different factors.

## Example Result

With the default setting, one run of the Monte Carlo experiment produced:

| k | Method | Exact recovery rate |
|---:|---|---:|
| 1 | K-means | 1.00 |
| 1 | K-means++ | 1.00 |
| 2 | K-means | 0.07 |
| 2 | K-means++ | 0.64 |

In this setting, K-means++ is more stable than standard K-means with random initialization.

## Notes

This is a small replication and diagnostic experiment, not a full reproduction of the original paper. The script focuses only on the synthetic lead-lag recovery setting and compares two clustering initializations.

The original paper also considers spectral clustering, financial market data, robustness analysis, and environmental data applications.
