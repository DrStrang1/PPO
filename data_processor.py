import os
import numpy as np


class DataLoader:
    """讀取 `dataset.npz`；N_stocks、特徵維度、因子數 K 皆由陣列形狀推斷（適配 FNSPID 標普 500 子集等任意 N）。"""
    def __init__(self, data_dir="./processed_data"):
        self.data_dir = data_dir
        npz_path = os.path.join(data_dir, "dataset.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Missing dataset file: {npz_path}")

        payload = np.load(npz_path, allow_pickle=True)
        self.features = payload["features"].astype(np.float32)  # [T, N, F_raw]
        self.returns = payload["returns"].astype(np.float32)  # [T, N]
        self.daily_benchmark_weights = payload["benchmark_weights"].astype(np.float32)  # [T, N]
        self.daily_factor_matrix = payload["factor_matrix"].astype(np.float32)  # [T, N, K]
        self.daily_benchmark_industry_exposure = payload["industry_exposure"].astype(np.float32)  # [T, J]
        self.daily_benchmark_factor_exposure = payload["factor_exposure"].astype(np.float32)  # [T, K]
        self.industry_matrix = payload["industry_matrix"].astype(np.float32)  # [N, J]

        if "dates" in payload:
            self.dates = payload["dates"].astype(str)
        else:
            self.dates = np.array([f"day_{i:04d}" for i in range(self.features.shape[0])], dtype=str)

        self.total_days = self.features.shape[0]
        self.N_stocks = self.features.shape[1]
        self.N_features = self.features.shape[2] + 1  # + benchmark weight feature

    def get_index_for_date(self, date_str):
        match = np.where(self.dates == date_str)[0]
        if len(match) > 0:
            return int(match[0])
        # Fallback for non-trading day strings: nearest previous date
        idx = np.searchsorted(self.dates, date_str, side="right") - 1
        idx = max(0, min(idx, self.total_days - 1))
        return int(idx)

    def get_features(self, date_index):
        return self.features[date_index]

    def get_returns(self, date_index):
        return self.returns[date_index]

    def get_daily_benchmark_weights(self, date_index):
        w = self.daily_benchmark_weights[date_index]
        s = np.sum(w)
        if s > 1e-8:
            w = w / s
        return w

    def get_daily_factor_matrix(self, date_index):
        return self.daily_factor_matrix[date_index]

    def get_benchmark_industry_exposure(self, date_index):
        return self.daily_benchmark_industry_exposure[date_index]

    def get_benchmark_factor_exposure(self, date_index):
        return self.daily_benchmark_factor_exposure[date_index]

    def get_static_industry_matrix(self):
        return self.industry_matrix
