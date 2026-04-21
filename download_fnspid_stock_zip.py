"""
僅從 Hugging Face 下載 FNSPID 股價壓縮包：Stock_price/full_history.zip

建議先啟用 hf_transfer（若已 pip install "huggingface_hub[hf_transfer]"）：
  export HF_HUB_ENABLE_HF_TRANSFER=1

用法：
  python download_fnspid_stock_zip.py
  python download_fnspid_stock_zip.py --out_dir ./fnspid_raw
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    p = argparse.ArgumentParser(description="下載 FNSPID full_history.zip（僅股價）")
    p.add_argument(
        "--out_dir",
        type=str,
        default="./fnspid_raw",
        help="複製 zip 到此目錄（預設 ./fnspid_raw）",
    )
    p.add_argument(
        "--filename",
        type=str,
        default="Stock_price/full_history.zip",
        help="資料集內相對路徑（一般不需改）",
    )
    args = p.parse_args()

    cache_path = hf_hub_download(
        repo_id="Zihan1004/FNSPID",
        repo_type="dataset",
        filename=args.filename,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "full_history.zip"
    shutil.copy2(cache_path, dest)
    print(f"Hub 快取: {cache_path}")
    print(f"已複製到: {dest.resolve()}")


if __name__ == "__main__":
    main()
