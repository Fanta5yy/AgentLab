"""本地服务配置。开发代理使用同一端口环境变量。"""

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ServerConfig:
    port: int = 8811
    workspace: Path | None = None
    decision_timeout: float = 600

    @classmethod
    def from_env(cls) -> "ServerConfig":
        value = os.getenv("AGENTLAB_SERVER_PORT", str(cls.port))
        if not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= 65535:
            raise ValueError("AGENTLAB_SERVER_PORT 必须是 1 到 65535 的整数")
        return cls(port=int(value))
