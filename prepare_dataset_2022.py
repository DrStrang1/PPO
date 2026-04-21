import argparse
import os
import numpy as np


def business_days_2022():
    days = np.arange(np.datetime64("2022-01-01"), np.datetime64("2023-01-01"))
    weekdays = days[np.is_busday(days)]
    return weekdays.astype(str)


def normalize_weights(w):
    s = np.sum(w, axis=1, keepdims=True)
    s = np.where(s <= 1e-8, 1.0, s)
    return w / s


def build_synthetic_dataset(out_path, n_days=252, n_stocks=120, n_features=3, n_factors=8, n_industries=20):
    rng = np.random.default_rng(42)
    features = rng.normal(0, 1, size=(n_days, n_stocks, n_features)).astype(np.float32)
    returns = rng.normal(0.0002, 0.01, size=(n_days, n_stocks)).astype(np.float32)
    benchmark_weights = rng.uniform(0, 1, size=(n_days, n_stocks)).astype(np.float32)
    benchmark_weights = normalize_weights(benchmark_weights).astype(np.float32)
    factor_matrix = rng.normal(0, 1, size=(n_days, n_stocks, n_factors)).astype(np.float32)
    industry_matrix = np.zeros((n_stocks, n_industries), dtype=np.float32)
    industry_ids = rng.integers(0, n_industries, size=n_stocks)
    industry_matrix[np.arange(n_stocks), industry_ids] = 1.0

    industry_exposure = np.einsum("tn,nj->tj", benchmark_weights, industry_matrix).astype(np.float32)
    factor_exposure = np.einsum("tn,tnk->tk", benchmark_weights, factor_matrix).astype(np.float32)

    dates = business_days_2022()[:n_days]
    np.savez(
        out_path,
        features=features,
        returns=returns,
        benchmark_weights=benchmark_weights,
        factor_matrix=factor_matrix,
        industry_exposure=industry_exposure,
        factor_exposure=factor_exposure,
        industry_matrix=industry_matrix,
        dates=dates,
    )


def subset_existing_dataset(source_npz, out_path):
    payload = np.load(source_npz, allow_pickle=True)
    dates = payload["dates"].astype(str)
    mask = (dates >= "2022-01-01") & (dates <= "2022-12-31")
    if np.sum(mask) < 60:
        raise ValueError("Not enough 2022 samples found in source dataset.")

    np.savez(
        out_path,
        features=payload["features"][mask],
        returns=payload["returns"][mask],
        benchmark_weights=payload["benchmark_weights"][mask],
        factor_matrix=payload["factor_matrix"][mask],
        industry_exposure=payload["industry_exposure"][mask],
        factor_exposure=payload["factor_exposure"][mask],
        industry_matrix=payload["industry_matrix"],
        dates=dates[mask],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./processed_data")
    parser.add_argument("--source_npz", type=str, default="")
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    out_path = os.path.join(args.data_dir, "dataset.npz")

    if args.source_npz:
        subset_existing_dataset(args.source_npz, out_path)
        print(f"Saved 2022 subset dataset to {out_path}")
    else:
        build_synthetic_dataset(out_path=out_path)
        print(f"Saved synthetic 2022 dataset to {out_path}")


if __name__ == "__main__":
    main()
