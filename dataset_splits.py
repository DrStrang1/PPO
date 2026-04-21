"""
依 `dataset.npz` 內 `dates` 交易日順序做連續三段切分（預設 70%% / 15%% / 15%%），
供 `arguments.apply_ratio_split_to_args` 覆寫 `train_*` / `val_*` / `test_*` 邊界。

與論文實驗設定一致：時間順序連續切分，非曆年硬切。
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np


def load_dates_from_npz(data_dir: str) -> np.ndarray:
    path = os.path.join(data_dir, "dataset.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 {path}")
    z = np.load(path, allow_pickle=True)
    if "dates" not in z.files:
        raise KeyError("dataset.npz 缺少 `dates` 欄位")
    return z["dates"].astype(str)


def compute_ratio_split_indices(
    total_days: int, train_ratio: float, val_ratio: float
) -> Tuple[int, int, int, int]:
    """
    回傳 (n_train, n_val, n_test, T) 均為整數長度，且 n_train+n_val+n_test == T。
    各段至少 1 日（在 T 足夠時）。
    """
    T = int(total_days)
    if T < 3:
        raise ValueError(f"交易日過少 (T={T})，無法切三段")
    tr = float(train_ratio)
    vr = float(val_ratio)
    if tr <= 0 or vr <= 0 or tr + vr >= 1.0:
        raise ValueError("train_ratio、val_ratio 須為正且 train_ratio+val_ratio < 1")

    n_train = max(1, int(round(T * tr)))
    n_val = max(1, int(round(T * vr)))
    n_test = T - n_train - n_val
    if n_test < 1:
        n_test = 1
        n_val = max(1, T - n_train - n_test)
        n_train = T - n_val - n_test
        if n_train < 1:
            raise ValueError("樣本長度不足以依比例切 train/val/test")

    assert n_train + n_val + n_test == T
    return n_train, n_val, n_test, T


def apply_ratio_split_to_args(args) -> None:
    """就地覆寫 args 的六個日期邊界（僅在 args.manual_date_split 為 False 時由 arguments 呼叫）。"""
    dates = load_dates_from_npz(args.data_dir)
    T = len(dates)
    n_train, n_val, n_test, _ = compute_ratio_split_indices(
        T, args.train_ratio, args.val_ratio
    )

    i_train_end = n_train - 1
    i_val_end = n_train + n_val - 1

    args.train_start_date = str(dates[0])
    args.train_end_date = str(dates[i_train_end])
    args.val_start_date = str(dates[n_train])
    args.val_end_date = str(dates[i_val_end])
    args.test_start_date = str(dates[n_train + n_val])
    args.test_end_date = str(dates[T - 1])


def print_split_summary(data_dir: str, train_ratio: float, val_ratio: float) -> None:
    dates = load_dates_from_npz(data_dir)
    T = len(dates)
    n_train, n_val, n_test, _ = compute_ratio_split_indices(T, train_ratio, val_ratio)
    print(f"data_dir={data_dir}  T={T}")
    print(
        f"train: {dates[0]} .. {dates[n_train - 1]}  ({n_train} 日, {n_train / T:.1%})"
    )
    print(
        f"val:   {dates[n_train]} .. {dates[n_train + n_val - 1]}  ({n_val} 日, {n_val / T:.1%})"
    )
    print(
        f"test:  {dates[n_train + n_val]} .. {dates[T - 1]}  ({n_test} 日, {n_test / T:.1%})"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="預覽 dataset.npz 之時間順序比例切分")
    p.add_argument("--data_dir", type=str, default="./processed_data")
    p.add_argument("--train_ratio", type=float, default=0.7)
    p.add_argument("--val_ratio", type=float, default=0.15)
    args = p.parse_args()
    print_split_summary(args.data_dir, args.train_ratio, args.val_ratio)


if __name__ == "__main__":
    main()
