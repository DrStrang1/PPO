"""
FNSPID 價量（僅需官方 preprocess 後之 stock_price_data_preprocessed）→ 本 repo 之 `dataset.npz`。

**本畢設預設**：僅使用 **2021–2023** 區間之日線收盤與成交量，**不使用新聞與 LLM**。

**狀態特徵 `features`（每檔 3 維，與 QP 因子一致）**：
  1. **動量（Momentum）**：20 日報酬 `P_{t}/P_{t-20} - 1`
  2. **流動性（Liquidity）**：`log(1 + DV_{20})`，其中 `DV_{20}` 為過去 20 日「收盤×成交量」之算術平均（成交金額 proxy，值越大代表流動性越好）
  3. **波動率（Volatility）**：20 日簡單報酬之滾動標準差

**因子矩陣 `factor_matrix`**：與上列三維相同，供 QP 層對因子暴露 `F'w` 施加約束；`benchmark_weights` 仍為 20 日平均成交金額加權並逐日正規化。
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _list_ticker_csvs(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"目錄不存在: {folder}")
    out = []
    for name in os.listdir(folder):
        if not name.lower().endswith(".csv"):
            continue
        base = name[:-4]
        if re.fullmatch(r"[A-Za-z0-9.\-]+", base):
            out.append(base.upper())
    return sorted(set(out))


def _read_price_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, on_bad_lines="warn")
    df.columns = [str(c).strip() for c in df.columns]
    colmap = {c.lower(): c for c in df.columns}
    date_col = None
    for key in ("date", "datetime"):
        if key in colmap:
            date_col = colmap[key]
            break
    if date_col is None:
        raise ValueError(f"價量檔需有 Date 欄: {path}")
    close_col = None
    for cand in ("adj close", "adj_close", "close"):
        if cand in colmap:
            close_col = colmap[cand]
            break
    if close_col is None:
        raise ValueError(f"價量檔需有 Close 或 Adj Close: {path}")
    vol_col = colmap.get("volume")
    if vol_col is None:
        raise ValueError(f"價量檔需有 Volume: {path}")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col], utc=True).dt.normalize(),
            "close": pd.to_numeric(df[close_col], errors="coerce"),
            "volume": pd.to_numeric(df[vol_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["date", "close"])
    return out.sort_values("date").reset_index(drop=True)


def build_dataset(
    price_dir: str,
    data_dir: str,
    start_date: str,
    end_date: str,
    max_stocks: int,
    min_valid_ratio: float,
    sector_csv: str,
) -> None:
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, "dataset.npz")

    tickers = _list_ticker_csvs(price_dir)
    if max_stocks > 0:
        tickers = tickers[:max_stocks]

    price_frames: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        p = os.path.join(price_dir, f"{t}.csv")
        if not os.path.isfile(p):
            p2 = os.path.join(price_dir, f"{t.lower()}.csv")
            p = p2 if os.path.isfile(p2) else p
        if not os.path.isfile(p):
            continue
        try:
            price_frames[t] = _read_price_csv(p)
        except (ValueError, OSError):
            continue

    if len(price_frames) < 20:
        raise RuntimeError(f"有效價量檔過少: {len(price_frames)}，請檢查 --price_dir 與檔名（須為 TICKER.csv）。")

    start = pd.Timestamp(start_date, tz="UTC")
    end = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)

    common: Optional[pd.DatetimeIndex] = None
    for _, df in price_frames.items():
        sub = df[(df["date"] >= start) & (df["date"] < end)]
        if sub.empty:
            continue
        didx = pd.DatetimeIndex(sub["date"].unique()).sort_values()
        common = didx if common is None else common.intersection(didx)

    if common is None or len(common) < 50:
        raise RuntimeError("交集交易日過少，請放寬日期或檢查資料。")

    kept: List[str] = []
    for t in tickers:
        if t not in price_frames:
            continue
        sub = price_frames[t]
        sub = sub[(sub["date"] >= start) & (sub["date"] < end)]
        ratio = sub["date"].isin(common).mean() if len(sub) else 0.0
        if ratio >= min_valid_ratio:
            kept.append(t)

    if len(kept) < 20:
        raise RuntimeError(f"通過 min_valid_ratio 的股票過少: {len(kept)}，可調低 --min_valid_ratio。")

    n_days = len(common)
    n_stocks = len(kept)
    close_mat = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    vol_mat = np.full((n_days, n_stocks), np.nan, dtype=np.float64)

    for j, t in enumerate(kept):
        sub = price_frames[t]
        sub = sub[(sub["date"] >= start) & (sub["date"] < end)].set_index("date").reindex(common)
        close_mat[:, j] = sub["close"].values
        vol_mat[:, j] = sub["volume"].values

    close_df = pd.DataFrame(close_mat, index=common, columns=kept)
    vol_df = pd.DataFrame(vol_mat, index=common, columns=kept)
    close_df = close_df.ffill().bfill()
    vol_df = vol_df.replace(0, np.nan).ffill().bfill()

    rets = close_df.pct_change().fillna(0.0)
    mom20 = close_df.pct_change(20).fillna(0.0)
    vol20 = rets.rolling(20).std().fillna(0.0)
    dollar_vol = (close_df * vol_df).rolling(20).mean().ffill().bfill()
    liquidity = np.log1p(np.maximum(dollar_vol, 0.0))

    feat_mom = mom20.values.astype(np.float32)
    feat_liq = liquidity.values.astype(np.float32)
    feat_vol = vol20.values.astype(np.float32)
    features = np.stack([feat_mom, feat_liq, feat_vol], axis=-1).astype(np.float32)
    factor_matrix = features.copy()

    returns = rets.values.astype(np.float32)

    bw = dollar_vol.values.astype(np.float32)
    bw = np.maximum(bw, 0.0)
    s = bw.sum(axis=1, keepdims=True)
    s[s <= 1e-8] = 1.0
    benchmark_weights = (bw / s).astype(np.float32)

    if sector_csv and os.path.isfile(sector_csv):
        sec_df = pd.read_csv(sector_csv)
        cols = {str(c).strip().lower(): c for c in sec_df.columns}
        sym_c = cols.get("symbol") or cols.get("ticker")
        if sym_c is None:
            raise RuntimeError("sector_csv 需含 Symbol 或 ticker 欄")
        gics_c = cols.get("gics sector") or cols.get("sector") or cols.get("industry")
        m = {}
        for _, row in sec_df.iterrows():
            sym = str(row[sym_c]).strip().upper().replace(".", "-")
            m[sym] = str(row[gics_c]).strip() if gics_c else "Unknown"
        sector_list = [m.get(t, "Unknown") for t in kept]
    else:
        sector_list = ["Unknown"] * n_stocks

    uniq = sorted(set(sector_list))
    s2i = {s: i for i, s in enumerate(uniq)}
    industry_matrix = np.zeros((n_stocks, len(uniq)), dtype=np.float32)
    for i, sec in enumerate(sector_list):
        industry_matrix[i, s2i[sec]] = 1.0

    industry_exposure = np.einsum("tn,nj->tj", benchmark_weights, industry_matrix).astype(np.float32)
    factor_exposure = np.einsum("tn,tnk->tk", benchmark_weights, factor_matrix).astype(np.float32)

    dates = close_df.index.strftime("%Y-%m-%d").values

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
        tickers=np.array(kept),
        meta=np.array(
            [
                "source=FNSPID_price_only",
                f"price_dir={os.path.abspath(price_dir)}",
                f"start={start_date}",
                f"end={end_date}",
                "factors=momentum_20d,liquidity_log1p_avg_dollar_vol_20d,volatility_20d_ret_std",
                "features_same_as_factor_matrix_dim3",
            ]
        ),
    )
    print(f"已輸出: {out_path}")
    print(f"T={n_days}, N={n_stocks}, F={features.shape[-1]}, K={factor_matrix.shape[-1]}")


def main() -> None:
    p = argparse.ArgumentParser(description="FNSPID 價量 preprocessed → dataset.npz（三因子）")
    p.add_argument("--price_dir", type=str, required=True, help="stock_price_data_preprocessed 路徑")
    p.add_argument("--data_dir", type=str, default="./processed_data")
    p.add_argument("--start_date", type=str, default="2021-01-01")
    p.add_argument("--end_date", type=str, default="2023-12-31")
    p.add_argument("--max_stocks", type=int, default=0, help="0 表示不限制")
    p.add_argument("--min_valid_ratio", type=float, default=0.7)
    p.add_argument("--sector_csv", type=str, default="", help="可選：含 Symbol 與 GICS Sector 之 CSV")
    args = p.parse_args()
    build_dataset(
        price_dir=args.price_dir,
        data_dir=args.data_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        max_stocks=args.max_stocks,
        min_valid_ratio=args.min_valid_ratio,
        sector_csv=args.sector_csv,
    )


if __name__ == "__main__":
    main()
