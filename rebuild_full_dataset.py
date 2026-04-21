import argparse
import os
from typing import Dict, List
import time

import numpy as np
import pandas as pd


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "UNH", "JPM",
    "V", "XOM", "LLY", "AVGO", "MA", "JNJ", "PG", "HD", "COST", "MRK",
    "ABBV", "CVX", "PEP", "ADBE", "KO", "WMT", "BAC", "CRM", "TMO", "CSCO",
    "MCD", "NFLX", "ACN", "ABT", "AMD", "LIN", "DHR", "WFC", "VZ", "DIS",
    "TXN", "INTC", "QCOM", "AMAT", "CAT", "NEE", "PM", "RTX", "LOW", "MS",
]


def download_ohlcv_yf(tickers: List[str], start: str, end: str, chunk_size: int = 8):
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Please install yfinance: pip install yfinance") from exc

    frames = []
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        success = False
        for retry in range(4):
            try:
                df = yf.download(
                    tickers=chunk,
                    start=start,
                    end=end,
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                    threads=False,
                )
                if not df.empty:
                    frames.append(df)
                    success = True
                    break
            except Exception:
                pass
            time.sleep(1.5 * (retry + 1))
        if not success:
            print(f"Warning: failed download chunk {chunk}")
        time.sleep(1.0)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1)


def download_ohlcv_stooq(tickers: List[str], start: str, end: str):
    try:
        from pandas_datareader import data as web
    except ImportError as exc:
        raise ImportError("Please install pandas-datareader: pip install pandas-datareader") from exc

    all_close = {}
    all_volume = {}
    for t in tickers:
        symbol = f"{t.replace('.', '-')}.US"
        try:
            df = web.DataReader(symbol, "stooq", start=start, end=end).sort_index()
            if "Close" not in df.columns or "Volume" not in df.columns:
                continue
            all_close[t] = df["Close"]
            all_volume[t] = df["Volume"]
            time.sleep(0.2)
        except Exception:
            continue
    if not all_close:
        raise RuntimeError("No data downloaded from Stooq.")

    close = pd.DataFrame(all_close).sort_index()
    volume = pd.DataFrame(all_volume).sort_index()
    cols = pd.MultiIndex.from_product([close.columns, ["Close"]])
    close_multi = pd.DataFrame(close.values, index=close.index, columns=cols)
    cols_v = pd.MultiIndex.from_product([volume.columns, ["Volume"]])
    vol_multi = pd.DataFrame(volume.values, index=volume.index, columns=cols_v)
    return pd.concat([close_multi, vol_multi], axis=1)


def extract_field(data: pd.DataFrame, tickers: List[str], field: str):
    mats = {}
    for t in tickers:
        if (t, field) in data.columns:
            mats[t] = data[(t, field)]
    if not mats:
        raise RuntimeError(f"No field found in downloaded data: {field}")
    out = pd.DataFrame(mats).sort_index()
    return out


def fetch_sector_map(tickers: List[str]) -> Dict[str, str]:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Please install yfinance: pip install yfinance") from exc

    sector_map = {}
    for t in tickers:
        sector = "Unknown"
        try:
            info = yf.Ticker(t).info
            sector = info.get("sector", "Unknown") or "Unknown"
        except Exception:
            sector = "Unknown"
        sector_map[t] = sector
    return sector_map


def rolling_beta(stock_ret: np.ndarray, market_ret: np.ndarray, window: int = 60):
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


def build_dataset(data_dir: str, start: str, end: str, min_valid_ratio: float):
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, "dataset.npz")

    tickers = [t.replace("-", ".") for t in DEFAULT_TICKERS]
    raw = download_ohlcv_yf(tickers, start=start, end=end)
    if raw.empty:
        print("Yahoo source failed, fallback to Stooq...")
        raw = download_ohlcv_stooq(tickers, start=start, end=end)
    close = extract_field(raw, tickers, "Close")
    volume = extract_field(raw, tickers, "Volume")

    valid_ratio = close.notna().mean(axis=0)
    kept = valid_ratio[valid_ratio >= min_valid_ratio].index.tolist()
    if len(kept) < 20:
        raise RuntimeError("Too few valid tickers after filtering.")
    close = close[kept]
    volume = volume[kept]

    close = close.ffill().bfill()
    volume = volume.ffill().bfill().replace(0, np.nan).ffill().bfill()

    rets = close.pct_change().fillna(0.0)
    mom5 = close.pct_change(5).fillna(0.0)
    vol20 = rets.rolling(20).std().fillna(0.0)
    logv = np.log1p(volume)
    vmean = logv.rolling(20).mean()
    vstd = logv.rolling(20).std().replace(0, np.nan)
    vz = ((logv - vmean) / vstd).fillna(0.0)

    market_ret = rets.mean(axis=1).values.astype(np.float32)
    beta60 = rolling_beta(rets.values.astype(np.float32), market_ret, window=60)
    mom20 = close.pct_change(20).fillna(0.0).values.astype(np.float32)
    vol20_np = vol20.values.astype(np.float32)

    # Use average dollar volume proxy for size factor when market cap unavailable
    dollar_vol = (close * volume).rolling(20).mean().fillna(method="bfill").fillna(method="ffill")
    size_proxy = np.log1p(dollar_vol).values.astype(np.float32)

    dates = close.index.strftime("%Y-%m-%d").values
    n_days = len(dates)
    n_stocks = len(kept)

    features = np.stack([mom5.values, vol20.values, vz.values], axis=-1).astype(np.float32)
    returns = rets.values.astype(np.float32)

    # Benchmark: size-proxy weighted among active names
    size_w = size_proxy.copy()
    size_w[size_w < 0] = 0
    size_w_sum = np.sum(size_w, axis=1, keepdims=True)
    size_w_sum[size_w_sum <= 1e-8] = 1.0
    benchmark_weights = (size_w / size_w_sum).astype(np.float32)

    # Industry matrix
    sector_map = fetch_sector_map(kept)
    sectors = sorted(list(set(sector_map.values())))
    s2i = {s: i for i, s in enumerate(sectors)}
    industry_matrix = np.zeros((n_stocks, len(sectors)), dtype=np.float32)
    for i, t in enumerate(kept):
        industry_matrix[i, s2i[sector_map[t]]] = 1.0

    # Factor matrix: beta, size, momentum20, volatility20
    factor_matrix = np.stack([beta60, size_proxy, mom20, vol20_np], axis=-1).astype(np.float32)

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
    )
    print(f"Saved full dataset to {out_path}")
    print(f"Days={n_days}, Stocks={n_stocks}, Features={features.shape[-1]}, Factors={factor_matrix.shape[-1]}")


def main():
    parser = argparse.ArgumentParser(description="Rebuild full market dataset from public data")
    parser.add_argument("--data_dir", type=str, default="./processed_data")
    parser.add_argument("--start_date", type=str, default="2019-01-01")
    parser.add_argument("--end_date", type=str, default="2024-01-01")
    parser.add_argument("--min_valid_ratio", type=float, default=0.9)
    args = parser.parse_args()
    build_dataset(
        data_dir=args.data_dir,
        start=args.start_date,
        end=args.end_date,
        min_valid_ratio=args.min_valid_ratio,
    )


if __name__ == "__main__":
    main()
