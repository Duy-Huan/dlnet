"""Network helpers shared by the MCP fetch tool and `dlnet update`.

Every request goes through an opener that refuses non-public addresses (checked on the address
actually connected to, against DNS rebinding) and non-https redirects. The opener does not read
HTTPS_PROXY: a proxy would connect on our behalf and defeat the address check, so proxies are
unsupported.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "dlnet-service"


class _PublicHTTPSConnection(http.client.HTTPSConnection):
    """Refuse to talk to a non-public address: checked on the address actually connected to, so a DNS
    answer that changes between the check and the request (DNS rebinding) cannot reach the intranet."""

    def connect(self):
        super().connect()
        ip = self.sock.getpeername()[0]
        if not ipaddress.ip_address(ip.split("%")[0]).is_global:
            self.sock.close()
            raise OSError(f"{self.host} connected to a non-public address ({ip}); refused")


# Where Linux distributions keep the trusted CA certificates. The OpenSSL inside a frozen bundle
# (rpm, deb, tar.gz) was built elsewhere and finds none of them by itself.
CA_BUNDLES = (
    "/etc/pki/tls/certs/ca-bundle.crt",  # Fedora, RHEL
    "/etc/ssl/certs/ca-certificates.crt",  # Debian, Ubuntu
    "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
    "/etc/ssl/cert.pem",  # macOS, Alpine
)


DRAIN_LIMIT = 1 << 20  # an unread request body up to this size is read and dropped


def settle_unread_body(handler) -> bool:
    """Call before answering a POST/PUT whose body was not read (an early 401/403/400/404/413).

    On a keep-alive connection the unread body bytes would be parsed as the next request line (a
    raw 501 page in the browser, BUG-016). A body of at most DRAIN_LIMIT bytes is read and dropped;
    anything else (bigger, chunked, bad Content-Length) makes the connection close after the
    answer. Returns True when the answer must carry `Connection: close`."""
    if handler.headers.get("Transfer-Encoding"):
        handler.close_connection = True
        return True
    try:
        n = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        n = -1
    if 0 <= n <= DRAIN_LIMIT:
        handler.rfile.read(n)
        return False
    handler.close_connection = True
    return True


def certifi_bundle() -> str | None:
    """The CA bundle shipped inside the frozen program (certifi), or None when it is absent."""
    try:
        import certifi
    except ImportError:
        return None
    return certifi.where()


def tls_context() -> ssl.SSLContext:
    """The default TLS context plus the first CA bundle that exists: SSL_CERT_FILE, then the system
    paths (Fedora, Debian/Ubuntu ...), then the bundled certifi (a minimal Ubuntu has no
    ca-certificates package).

    An unreadable or invalid file is skipped: a missing CA store must not be hidden, but a bad
    candidate must not stop the other ones either."""
    ctx = ssl.create_default_context()
    for path in (os.environ.get("SSL_CERT_FILE"), *CA_BUNDLES, certifi_bundle()):
        if path and os.path.isfile(path):
            try:
                ctx.load_verify_locations(path)
            except (ssl.SSLError, OSError):
                continue
            break
    return ctx


class _PublicHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self):
        super().__init__(context=tls_context())

    def https_open(self, req):
        return self.do_open(_PublicHTTPSConnection, req, context=self._context)


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is a new request: it must be https too (its address is checked on connect)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise urllib.error.URLError(f"redirect to a non-https URL refused: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_fetch_opener = urllib.request.build_opener(_PublicHTTPSHandler, _HttpsOnlyRedirect)


def _open(req, timeout):
    return _fetch_opener.open(req, timeout=timeout)


def get_json(url: str, timeout: float = 15):
    """GET `url` (https only) and parse the JSON body."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise urllib.error.URLError(f"only https URLs are fetched: {url}")
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    with _open(req, timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def final_url(url: str, timeout: float = 15) -> str:
    """The address `url` ends at after its redirects (https only, as every request here)."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise urllib.error.URLError(f"only https URLs are fetched: {url}")
    with _open(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout) as r:
        return str(r.geturl())


def get_text(url: str, timeout: float = 15) -> str:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise urllib.error.URLError(f"only https URLs are fetched: {url}")
    with _open(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout) as r:
        return r.read().decode("utf-8", "replace")


def download(url, dest, sha256=None, max_bytes=2 * 1024**3, progress=None, timeout: float = 60):
    """Download `url` to `dest` through `dest.part`: hash checked, then an atomic replace. Any
    failure (network, size, hash) deletes the `.part` file and raises."""
    if urllib.parse.urlsplit(url).scheme != "https":
        raise urllib.error.URLError(f"only https URLs are fetched: {url}")
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    h, got = hashlib.sha256(), 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with _open(req, timeout) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                got += len(chunk)
                if got > max_bytes:
                    raise OSError(f"download larger than {max_bytes} bytes: refused")
                h.update(chunk)
                f.write(chunk)
                if progress:
                    progress(got)
            want = getattr(r, "headers", {}).get("Content-Length")
            if want and got < int(want):  # `read(n)` says nothing about a cut connection
                raise urllib.error.URLError(f"the connection closed after {got} of {want} bytes")
        if sha256 and h.hexdigest() != sha256.lower():
            raise OSError(
                f"sha256 mismatch for {dest.name}: expected {sha256}, got {h.hexdigest()}"
            )
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return dest
