"""
Build dataset.npz for US equities (S&P 500 universe) from Yahoo Finance via yfinance.

Output schema matches data_processor.DataLoader expectations:
  features (T, N, 3), returns (T, N), benchmark_weights (T, N),
  factor_matrix (T, N, 4), industry_exposure (T, J), factor_exposure (T, 4),
  industry_matrix (N, J), dates (T,), tickers (N,)
"""

from __future__ import annotations

import argparse
import io
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def ensure_yfinance():
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("請安裝 yfinance: pip install yfinance") from exc
    return yf


def _normalize_sp500_symbols(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(".", "-", regex=False)
        .str.strip()
    )


def load_sp500_from_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    col_sym = None
    col_sec = None
    for c in df.columns:
        cl = str(c).strip().lower()
        if cl in ("symbol", "ticker", "tickers"):
            col_sym = c
        if cl in ("gics sector", "sector", "industry", "gics_sector"):
            col_sec = c
    if col_sym is None:
        raise RuntimeError(f"CSV 需包含 Symbol/ticker 欄位: {path}")
    if col_sec is None:
        df = df.rename(columns={col_sym: "Symbol"})
        df["GICS Sector"] = "Unknown"
    else:
        df = df[[col_sym, col_sec]].rename(columns={col_sym: "Symbol", col_sec: "GICS Sector"})
    df["Symbol"] = _normalize_sp500_symbols(df["Symbol"])
    df["GICS Sector"] = df["GICS Sector"].astype(str).str.strip()
    return df.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)


def fetch_sp500_table_wikipedia(
    cache_path: Optional[str] = None,
    retries: int = 6,
    sleep_min: float = 1.0,
    sleep_max: float = 2.0,
) -> pd.DataFrame:
    """S&P 500 成分與產業（GICS Sector），來源：Wikipedia（帶瀏覽器 UA + 重試）。"""
    try:
        import requests
    except ImportError as exc:
        raise ImportError("請安裝 requests: pip install requests") from exc

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    last_err: Optional[Exception] = None
    html: Optional[str] = None
    for i in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            html = resp.text
            if cache_path:
                cache_dir = os.path.dirname(cache_path)
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(html)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep((2**i) + random.uniform(sleep_min, sleep_max))
    if html is None:
        raise RuntimeError(f"無法從 Wikipedia 取得 S&P500 列表: {last_err}")

    tables = pd.read_html(io.StringIO(html))
    df = tables[0]
    if "Symbol" not in df.columns or "GICS Sector" not in df.columns:
        raise RuntimeError("Wikipedia 表格欄位變更，請檢查頁面結構。")
    out = df[["Symbol", "GICS Sector"]].copy()
    out["Symbol"] = _normalize_sp500_symbols(out["Symbol"])
    out["GICS Sector"] = out["GICS Sector"].astype(str).str.strip()
    return out.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)


def resolve_constituents(
    constituents_csv: str,
    data_dir: str,
    wiki_retries: int,
    wiki_sleep_min: float,
    wiki_sleep_max: float,
) -> pd.DataFrame:
    if constituents_csv:
        return load_sp500_from_csv(constituents_csv)
    cache = os.path.join(data_dir, "sp500_wikipedia_constituents.html")
    return fetch_sp500_table_wikipedia(
        cache_path=cache,
        retries=wiki_retries,
        sleep_min=wiki_sleep_min,
        sleep_max=wiki_sleep_max,
    )


def download_close_volume_chunked(
    yf,
    tickers: List[str],
    start: str,
    end: str,
    chunk_size: int,
    inter_chunk_sleep: Tuple[float, float],
    retries: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """下載 Close 與 Volume，分批 + 重試 + sleep。"""
    close_parts: List[pd.DataFrame] = []
    vol_parts: List[pd.DataFrame] = []

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        last_err = None
        for r in range(retries):
            try:
                raw = yf.download(
                    tickers=chunk,
                    start=start,
                    end=end,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                    threads=False,
                )
                if raw.empty:
                    raise RuntimeError("empty frame")
                c = pd.DataFrame()
                v = pd.DataFrame()
                if len(chunk) == 1:
                    t = chunk[0]
                    if "Close" in raw.columns:
                        c[t] = raw["Close"]
                        v[t] = raw["Volume"]
                    else:
                        raise RuntimeError("unexpected single-ticker columns")
                else:
                    for t in chunk:
                        if (t, "Close") not in raw.columns:
                            continue
                        c[t] = raw[(t, "Close")]
                        v[t] = raw[(t, "Volume")]
                if not c.empty:
                    close_parts.append(c)
                    vol_parts.append(v)
                    last_err = None
                    break
            except Exception as e:  # noqa: BLE001
                last_err = e
            backoff = 1.5 * (2**r) + random.uniform(inter_chunk_sleep[0], inter_chunk_sleep[1])
            time.sleep(backoff)
        if last_err is not None:
            print(f"[WARN] chunk failed after retries: {chunk[:3]}... err={last_err}")
        time.sleep(random.uniform(inter_chunk_sleep[0], inter_chunk_sleep[1]))

    if not close_parts:
        raise RuntimeError("未能下載任何價量資料，請檢查網路或稍後再試。")

    close_df = pd.concat(close_parts, axis=1).sort_index()
    vol_df = pd.concat(vol_parts, axis=1).sort_index()
    close_df = close_df.loc[:, ~close_df.columns.duplicated()]
    vol_df = vol_df.reindex(columns=close_df.columns)
    return close_df, vol_df


def rolling_beta(stock_ret: np.ndarray, market_ret: np.ndarray, window: int = 60) -> np.ndarray:
    t_len, n_stocks = stock_ret.shape
    out = np.zeros((t_len, n_stocks), dtype=np.float32)
    for t in range(t_len):
        s = max(0, t - window + 1)
        x = market_ret[s : t + 1]
        var_x = np.var(x) + 1e-8
        y = stock_ret[s : t + 1]
        cov = np.mean((y - y.mean(axis=0, keepdims=True)) * (x[:, None] - x.mean()), axis=0)
        out[t] = cov / var_x
    return out


def build_dataset(
    data_dir: str,
    start_date: str,
    end_date: str,
    max_stocks: int,
    chunk_size: int,
    inter_chunk_sleep_min: float,
    inter_chunk_sleep_max: float,
    chunk_retries: int,
    min_valid_ratio: float,
    constituents_csv: str,
    wiki_retries: int,
    wiki_sleep_min: float,
    wiki_sleep_max: float,
) -> None:
    yf = ensure_yfinance()
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, "dataset.npz")

    cons = resolve_constituents(
        constituents_csv=constituents_csv,
        data_dir=data_dir,
        wiki_retries=wiki_retries,
        wiki_sleep_min=wiki_sleep_min,
        wiki_sleep_max=wiki_sleep_max,
    )
    tickers = cons["Symbol"].tolist()
    sectors = cons.set_index("Symbol")["GICS Sector"].to_dict()
    if max_stocks > 0:
        tickers = tickers[:max_stocks]

    sleep_rng = (inter_chunk_sleep_min, inter_chunk_sleep_max)
    close_df, vol_df = download_close_volume_chunked(
        yf=yf,
        tickers=tickers,
        start=start_date,
        end=end_date,
        chunk_size=chunk_size,
        inter_chunk_sleep=sleep_rng,
        retries=chunk_retries,
    )

    valid_ratio = close_df.notna().mean(axis=0)
    kept = valid_ratio[valid_ratio >= min_valid_ratio].index.tolist()
    if len(kept) < 50:
        raise RuntimeError(f"有效股票過少: {len(kept)}，可調低 --min_valid_ratio 或檢查日期區間。")
    close_df = close_df[kept]
    vol_df = vol_df[kept]

    close_df = close_df.ffill().bfill()
    vol_df = vol_df.replace(0, np.nan).ffill().bfill()

    rets = close_df.pct_change().fillna(0.0)
    mom5 = close_df.pct_change(5).fillna(0.0)
    vol20 = rets.rolling(20).std().fillna(0.0)
    logv = np.log1p(vol_df)
    vmean = logv.rolling(20).mean()
    vstd = logv.rolling(20).std().replace(0, np.nan)
    vz = ((logv - vmean) / vstd).fillna(0.0)

    dates = close_df.index.strftime("%Y-%m-%d").values
    n_days = len(dates)
    n_stocks = len(kept)

    features = np.stack([mom5.values, vol20.values, vz.values], axis=-1).astype(np.float32)
    returns = rets.values.astype(np.float32)

    # Benchmark：以「20 日平均美元成交額」作為權重 proxy（每日再正規化）
    dollar_vol = (close_df * vol_df).rolling(20).mean().ffill().bfill()
    bw = dollar_vol.values.astype(np.float32)
    bw = np.maximum(bw, 0.0)
    s = bw.sum(axis=1, keepdims=True)
    s[s <= 1e-8] = 1.0
    benchmark_weights = (bw / s).astype(np.float32)

    market_ret = np.mean(returns, axis=1).astype(np.float32)
    beta60 = rolling_beta(returns, market_ret, window=60)
    mom20 = close_df.pct_change(20).fillna(0.0).values.astype(np.float32)
    vol20_np = vol20.values.astype(np.float32)
    size_proxy = np.log1p(np.maximum(close_df.values.astype(np.float32), 0.0))
    factor_matrix = np.stack([beta60, size_proxy, mom20, vol20_np], axis=-1).astype(np.float32)

    sector_list = [sectors.get(t, "Unknown") for t in kept]
    uniq = sorted(set(sector_list))
    s2i = {s: i for i, s in enumerate(uniq)}
    industry_matrix = np.zeros((n_stocks, len(uniq)), dtype=np.float32)
    for i, sec in enumerate(sector_list):
        industry_matrix[i, s2i[sec]] = 1.0

    industry_exposure = np.einsum("tn,nj->tj", benchmark_weights, industry_matrix).astype(np.float32)
    factor_exposure = np.einsum("tn,tnk->tk", benchmark_weights, factor_matrix).astype(np.float32)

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
                f"universe=S&P500",
                f"start={start_date}",
                f"end={end_date}",
                "benchmark_proxy=20d_avg_dollar_volume",
                (
                    "industry_source=CSV"
                    if constituents_csv
                    else "industry_source=Wikipedia_GICS_Sector"
                ),
            ]
        ),
    )
    print(f"已輸出: {out_path}")
    print(f"T={n_days}, N={n_stocks}, F={features.shape[-1]}, K={factor_matrix.shape[-1]}")


def main():
    parser = argparse.ArgumentParser(description="S&P 500 + Yahoo Finance -> dataset.npz")
    parser.add_argument("--data_dir", type=str, default="./processed_data")
    parser.add_argument("--start_date", type=str, default="2023-01-01")
    parser.add_argument("--end_date", type=str, default="2024-12-31")
    parser.add_argument("--max_stocks", type=int, default=0, help="0 表示全部成分（下載較久）")
    parser.add_argument("--chunk_size", type=int, default=20)
    parser.add_argument("--inter_chunk_sleep_min", type=float, default=1.0)
    parser.add_argument("--inter_chunk_sleep_max", type=float, default=2.0)
    parser.add_argument("--chunk_retries", type=int, default=5)
    parser.add_argument("--min_valid_ratio", type=float, default=0.85)
    parser.add_argument(
        "--constituents_csv",
        type=str,
        default="",
        help="若 Wikipedia 403，可改用手動 CSV（欄位: Symbol, GICS Sector）",
    )
    parser.add_argument("--wiki_retries", type=int, default=6)
    parser.add_argument("--wiki_sleep_min", type=float, default=1.0)
    parser.add_argument("--wiki_sleep_max", type=float, default=2.0)
    args = parser.parse_args()
    build_dataset(
        data_dir=args.data_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        max_stocks=args.max_stocks,
        chunk_size=args.chunk_size,
        inter_chunk_sleep_min=args.inter_chunk_sleep_min,
        inter_chunk_sleep_max=args.inter_chunk_sleep_max,
        chunk_retries=args.chunk_retries,
        min_valid_ratio=args.min_valid_ratio,
        constituents_csv=args.constituents_csv,
        wiki_retries=args.wiki_retries,
        wiki_sleep_min=args.wiki_sleep_min,
        wiki_sleep_max=args.wiki_sleep_max,
    )


if __name__ == "__main__":
    main()
