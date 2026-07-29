"""Trust decisions that apply only to AgentLab's read-only web fetcher."""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

from agentlab.web.config import normalize_host


# Kept deliberately separate from sandbox.network: these hosts are safe for a
# public, unauthenticated GET, not for arbitrary shell traffic or uploads.
PREAPPROVED_WEB_FETCH_TARGETS = frozenset(
    {
        "platform.claude.com",
        "code.claude.com",
        "modelcontextprotocol.io",
        "github.com/anthropics",
        "agentskills.io",
        "docs.python.org",
        "en.cppreference.com",
        "docs.oracle.com",
        "learn.microsoft.com",
        "developer.mozilla.org",
        "go.dev",
        "pkg.go.dev",
        "www.php.net",
        "docs.swift.org",
        "kotlinlang.org",
        "ruby-doc.org",
        "doc.rust-lang.org",
        "www.typescriptlang.org",
        "react.dev",
        "angular.io",
        "vuejs.org",
        "nextjs.org",
        "expressjs.com",
        "nodejs.org",
        "bun.sh",
        "jquery.com",
        "getbootstrap.com",
        "tailwindcss.com",
        "d3js.org",
        "threejs.org",
        "redux.js.org",
        "webpack.js.org",
        "jestjs.io",
        "reactrouter.com",
        "docs.djangoproject.com",
        "flask.palletsprojects.com",
        "fastapi.tiangolo.com",
        "pandas.pydata.org",
        "numpy.org",
        "www.tensorflow.org",
        "pytorch.org",
        "scikit-learn.org",
        "matplotlib.org",
        "requests.readthedocs.io",
        "jupyter.org",
        "laravel.com",
        "symfony.com",
        "wordpress.org",
        "docs.spring.io",
        "hibernate.org",
        "tomcat.apache.org",
        "gradle.org",
        "maven.apache.org",
        "asp.net",
        "dotnet.microsoft.com",
        "nuget.org",
        "blazor.net",
        "reactnative.dev",
        "docs.flutter.dev",
        "developer.apple.com",
        "developer.android.com",
        "keras.io",
        "spark.apache.org",
        "huggingface.co",
        "www.kaggle.com",
        "www.mongodb.com",
        "redis.io",
        "www.postgresql.org",
        "dev.mysql.com",
        "www.sqlite.org",
        "graphql.org",
        "prisma.io",
        "docs.aws.amazon.com",
        "cloud.google.com",
        "kubernetes.io",
        "www.docker.com",
        "www.terraform.io",
        "www.ansible.com",
        "vercel.com/docs",
        "docs.netlify.com",
        "devcenter.heroku.com",
        "cypress.io",
        "selenium.dev",
        "docs.unity.com",
        "docs.unrealengine.com",
        "git-scm.com",
        "nginx.org",
        "httpd.apache.org",
    }
)


def canonical_web_url(value: str) -> str:
    """Return an exact, fragment-free public-web URL identity or ``""``.

    DNS/public-address validation remains in ``fetch_public_url``. This helper
    intentionally validates only the stable identity used by grants and cache.
    """

    try:
        parts = urlsplit(str(value or ""))
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    host = normalize_host(parts.hostname or "")
    if scheme not in {"http", "https"} or not host or parts.username is not None or parts.password is not None:
        return ""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return ""
    if host == "localhost" or host.endswith(".localhost"):
        return ""
    try:
        port = parts.port
    except ValueError:
        return ""
    netloc = host
    if port is not None and port != (443 if scheme == "https" else 80):
        netloc = f"{host}:{port}"
    return urlunsplit((scheme, netloc, parts.path or "/", parts.query, ""))


def is_preapproved_web_fetch_url(url: str) -> bool:
    canonical = canonical_web_url(url)
    if not canonical:
        return False
    parts = urlsplit(canonical)
    host = normalize_host(parts.hostname or "")
    if host in PREAPPROVED_WEB_FETCH_TARGETS:
        return True
    for entry in PREAPPROVED_WEB_FETCH_TARGETS:
        entry_host, separator, prefix = entry.partition("/")
        if not separator or host != entry_host:
            continue
        prefix = "/" + prefix
        path = parts.path or "/"
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


@dataclass(frozen=True, slots=True)
class WebReadGrant:
    """A non-persistent capability for one exact search-result URL."""

    url: str
    source_id: str = ""
    provider: str = ""


@dataclass(slots=True)
class WebReadGrantStore:
    """Run-scoped, bounded source capabilities issued by ``web_search``."""

    max_grants: int = 200
    _grants: dict[str, WebReadGrant] = field(default_factory=dict)

    def issue(self, *, url: str, source_id: str = "", provider: str = "") -> bool:
        canonical = canonical_web_url(url)
        if not canonical:
            return False
        if canonical not in self._grants and len(self._grants) >= self.max_grants:
            self._grants.pop(next(iter(self._grants)))
        self._grants[canonical] = WebReadGrant(canonical, source_id=source_id, provider=provider)
        return True

    def permits(self, url: str) -> bool:
        canonical = canonical_web_url(url)
        return bool(canonical and canonical in self._grants)

    def clear(self) -> None:
        self._grants.clear()
