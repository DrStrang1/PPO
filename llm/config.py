from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class SiliconFlowConfig:
    api_key: str
    base_url: str = "https://api.siliconflow.cn/v1"
    model: str = ""


def load_siliconflow_config() -> Optional[SiliconFlowConfig]:
    key = os.environ.get("SILICONFLOW_API_KEY", "").strip()
    if not key:
        return None
    return SiliconFlowConfig(
        api_key=key,
        base_url=os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").strip(),
        model=os.environ.get("SILICONFLOW_MODEL", "").strip(),
    )
