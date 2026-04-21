"""SiliconFlow API 最小封裝（需自行設定環境變數與端點格式）。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from llm.config import SiliconFlowConfig


class SiliconFlowClient:
    def __init__(self, cfg: "SiliconFlowConfig") -> None:
        self.cfg = cfg

    def get_embedding(self, prompt: str, dim: int) -> np.ndarray:
        """
        回傳長度 dim 的嵌入向量。若 HTTP 失敗則回傳零向量，避免訓練中斷。
        實際請求格式請依 SiliconFlow 當前 API 文件調整。
        """
        url = f"{self.cfg.base_url.rstrip('/')}/embeddings"
        payload = json.dumps(
            {"model": self.cfg.model or "BAAI/bge-large-zh-v1.5", "input": prompt}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            vec = np.array(data["data"][0]["embedding"], dtype=np.float32)
            if vec.size >= dim:
                return vec[:dim]
            out = np.zeros(dim, dtype=np.float32)
            out[: vec.size] = vec
            return out
        except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, ValueError):
            return np.zeros(dim, dtype=np.float32)
