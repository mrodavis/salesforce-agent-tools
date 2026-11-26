"""OAuth 2.0 for a server-to-server integration. Two flows, both without a person
signing in:

- Client credentials: the External Client App runs as one integration user.
- JWT bearer: a signed assertion (RS256) for a named user; the private key never
  leaves this process, and the app holds only the certificate.

Neither flow returns a refresh token. When a session expires, the client asks for a
new access token with the same flow. Tokens are never logged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse


class AuthError(Exception):
    """The token endpoint refused the request. Not retried: credentials need fixing."""


@dataclass(frozen=True)
class Token:
    access_token: str = field(repr=False)
    instance_url: str
    issued_at: float

    def __repr__(self) -> str:
        return f"Token(instance_url={self.instance_url!r}, access_token='***')"


class TokenProvider(Protocol):
    def fetch(self, http: Any) -> Token: ...


def _safe_base(url: str) -> str:
    """Tokens only travel over HTTPS. Plain HTTP is allowed only to this machine (the mock org)."""
    u = urlparse(url)
    if u.scheme == "https" or (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost")):
        return url.rstrip("/")
    raise AuthError(f"refusing to send credentials to {url!r}: HTTPS required")


def _exchange(http: Any, login_url: str, form: dict[str, str]) -> Token:
    r = http.post(f"{_safe_base(login_url)}/services/oauth2/token", data=form, headers={"Accept": "application/json"})
    if r.status_code != 200:
        try:
            body = r.json()
            detail = f"{body.get('error')}: {body.get('error_description')}"
        except ValueError:
            detail = r.text[:200]
        raise AuthError(f"token request failed ({r.status_code}) {detail}")
    body = r.json()
    return Token(
        access_token=body["access_token"],
        instance_url=_safe_base(body["instance_url"]),
        issued_at=float(body.get("issued_at", time.time() * 1000)) / 1000,
    )


@dataclass
class ClientCredentials:
    login_url: str
    client_id: str
    client_secret: str = field(repr=False)

    def fetch(self, http: Any) -> Token:
        return _exchange(
            http,
            self.login_url,
            {"grant_type": "client_credentials", "client_id": self.client_id, "client_secret": self.client_secret},
        )


@dataclass
class JwtBearer:
    login_url: str
    client_id: str
    username: str
    private_key_pem: str = field(repr=False)
    audience: str = "https://login.salesforce.com"  # https://test.salesforce.com for sandboxes
    lifetime_s: int = 180  # Salesforce accepts an exp at most 3 minutes out

    def assertion(self, now: float | None = None) -> str:
        import jwt

        now = time.time() if now is None else now
        claims = {"iss": self.client_id, "sub": self.username, "aud": self.audience, "exp": int(now) + self.lifetime_s}
        return jwt.encode(claims, self.private_key_pem, algorithm="RS256")

    def fetch(self, http: Any) -> Token:
        return _exchange(
            http,
            self.login_url,
            {"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": self.assertion()},
        )
