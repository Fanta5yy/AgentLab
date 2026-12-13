"""DeepSeek 官方独立搜索与网页抓取接口。与当前对话的模型连接无关。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from agentlab.config.defaults import DEFAULT_BASE_URL
from agentlab.config.env import read_agentlab_env
from agentlab.providers.connections import DEEPSEEK_PROVIDER_ID, resolve_api_key

MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_Result = TypeVar("_Result", bound=BaseModel)


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    date: str | None = None


class SearchResults(BaseModel):
    results: list[SearchHit]


class Page(BaseModel):
    title: str
    content: str


class WebError(Exception):
    """只把固定的错误说明交给工具层，不转发请求、异常原文或响应体。"""

    def __init__(self, kind: str, message: str, *, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retryable = retryable


def _http_error(status: int) -> WebError:
    kind, message = {
        400: ("web_invalid_request", "Check the query or public URL."),
        401: ("web_provider_auth", "Check the official DeepSeek API key."),
        402: ("web_provider_quota", "DeepSeek account balance is insufficient."),
        403: ("blocked_by_policy", "DeepSeek refused this request. Use another public source."),
        404: ("not_found", "No readable page was available. Use another public URL."),
        408: ("web_provider_timeout", "The DeepSeek request timed out."),
        413: ("web_invalid_request", "Reduce the request size."),
        429: ("rate_limited", "DeepSeek rate limit reached. Retry later."),
        504: ("web_provider_timeout", "DeepSeek timed out retrieving the source."),
    }.get(status, ("web_provider_error", "DeepSeek did not complete the request."))
    return WebError(kind, message, status=status, retryable=status in (408, 429) or status >= 500)


class DeepSeekWebClient:
    def __init__(self, cwd: Path, *, env: Mapping[str, str] | None = None) -> None:
        # 托管模式沿用宿主的工作区快照。只保留本接口需要的环境变量。
        values = read_agentlab_env(cwd) if env is None else env
        self._env = {"DEEPSEEK_API_KEY": values.get("DEEPSEEK_API_KEY", "")}

    def _api_key(self) -> str | None:
        return resolve_api_key(DEEPSEEK_PROVIDER_ID, env=self._env).api_key

    def available(self) -> bool:
        return bool(self._api_key())

    async def search(self, query: str, count: int) -> SearchResults:
        return await self._post("search", {"query": query, "count": count, "need_content": False}, SearchResults, 25)

    async def fetch(self, url: str, timeout: int) -> Page:
        page = await self._post("fetch", {"url": url}, Page, timeout)
        if not page.content.strip():
            raise WebError("extraction_empty", "DeepSeek returned no readable Markdown.", status=200)
        return page

    async def _post(
        self, action: Literal["search", "fetch"], body: dict, schema: type[_Result], timeout: int
    ) -> _Result:
        key = self._api_key()
        if not key:
            raise WebError("web_provider_unavailable", "Configure the official DeepSeek API key to use web tools.")
        # 目标网址只作为 JSON 数据传递。绝不向该网址或重定向目标发送凭据。
        endpoint = f"{DEFAULT_BASE_URL}/v1/tools/{action}"
        try:
            async with asyncio.timeout(timeout), httpx.AsyncClient(
                timeout=timeout, follow_redirects=False, trust_env=False
            ) as client:
                async with client.stream(
                    "POST", endpoint, json=body, headers={"Authorization": f"Bearer {key}"}
                ) as response:
                    if response.status_code != 200:
                        raise _http_error(response.status_code)
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(data) + len(chunk) > MAX_RESPONSE_BYTES:
                            raise WebError("response_too_large", "Use a smaller page or fewer results.", status=200)
                        data.extend(chunk)
            return schema.model_validate_json(data)
        except (TimeoutError, httpx.TimeoutException):
            raise WebError("web_provider_timeout", "DeepSeek request timed out.", retryable=True) from None
        except (httpx.HTTPError, OSError, UnicodeError):
            raise WebError("web_provider_unavailable", "Cannot reach the DeepSeek Web API.", retryable=True) from None
        except ValidationError:
            raise WebError("web_provider_error", "Invalid DeepSeek Web API response.", status=200) from None
