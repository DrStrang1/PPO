"""建立 LLM 客戶端；未配置 API 時回傳 None（與 --use_llm_signal 搭配時嵌入為零向量）。"""

from __future__ import annotations

from typing import Any, Optional


def create_llm_client() -> Optional[Any]:
    key = ""
    try:
        import os

        key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    except Exception:
        pass
    if not key:
        return None
    try:
        from llm.config import load_siliconflow_config
        from llm.providers.siliconflow import SiliconFlowClient

        cfg = load_siliconflow_config()
        if cfg is None:
            return None
        return SiliconFlowClient(cfg)
    except Exception:
        return None
