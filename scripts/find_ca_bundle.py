"""Find a CA bundle that can verify HTTPS to a URL on this network (used by download_models.sh).

Company networks (TLS-inspecting proxy) re-sign every HTTPS connection with the company CA. That CA is usually in the
OS trust store (that is why `uv` in setup.sh works: UV_SYSTEM_CERTS=true), but Python HTTP clients (httpx in
huggingface_hub, requests) use certifi's bundle by default, which does not have it. This script tries the candidate
bundles in order through the same proxy settings (HTTPS_PROXY / NO_PROXY) and prints the first one that works.

    python find_ca_bundle.py URL CANDIDATE [CANDIDATE ...]

stdout: the working bundle path (exit 0). stderr: one line per candidate tried.
Exit 1: no bundle verifies (prints the server certificate's issuer, i.e. the CA that is missing).
Exit 2: the network itself fails (proxy refused, DNS, timeout) — not a certificate problem.
"""
import os
import ssl
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request


def is_cert_error(exc: BaseException) -> bool:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(exc):
            return True
        exc = getattr(exc, "reason", None) if isinstance(exc, urllib.error.URLError) else (exc.__cause__ or exc.__context__)
    return False


def try_bundle(url: str, cafile: str | None) -> str | None:
    """None = TLS verified (any HTTP status is fine), "cert" = verification failed, else other error text."""
    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))  # ProxyHandler reads HTTPS_PROXY
    try:
        opener.open(urllib.request.Request(url, method="HEAD"), timeout=20).close()
        return None
    except urllib.error.HTTPError:
        return None  # got an HTTP answer, so the TLS handshake was verified
    except Exception as exc:  # noqa: BLE001
        return "cert" if is_cert_error(exc) else f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"


def server_issuer(url: str) -> str:
    """Issuer of the certificate the network actually presents (unverified, for the error message only)."""
    import http.client

    u = urllib.parse.urlsplit(url)
    host, port = u.hostname, u.port or 443
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    proxy = urllib.request.getproxies().get("https")
    if proxy and not urllib.request.proxy_bypass(host):
        p = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)
        conn = http.client.HTTPSConnection(p.hostname, p.port or 8080, context=ctx, timeout=20)
        conn.set_tunnel(host, port)
    else:
        conn = http.client.HTTPSConnection(host, port, context=ctx, timeout=20)
    conn.connect()
    der = conn.sock.getpeercert(binary_form=True)
    conn.close()
    with tempfile.NamedTemporaryFile("w", suffix=".pem", delete=False) as f:
        f.write(ssl.DER_cert_to_PEM_cert(der))
    try:
        info = ssl._ssl._test_decode_cert(f.name)  # stdlib, no extra package needed
    finally:
        os.unlink(f.name)
    return ", ".join("=".join(kv) for rdn in info.get("issuer", ()) for kv in rdn)


def main() -> int:
    url, candidates = sys.argv[1], sys.argv[2:]
    seen = set()
    other = None
    for c in candidates:
        if not c or c in seen or not os.path.isfile(c):
            continue
        seen.add(c)
        err = try_bundle(url, c)
        if err is None:
            print(f"  CA ok   {c}", file=sys.stderr)
            print(c)
            return 0
        print(f"  CA fail {c}" + ("" if err == "cert" else f"  ({err})"), file=sys.stderr)
        if err != "cert":
            other = err
            break  # not a certificate problem: other bundles will not help
    if other:
        print(f"  network error (not a certificate problem): {other}", file=sys.stderr)
        return 2
    try:
        print(f"  server certificate issuer: {server_issuer(url)}", file=sys.stderr)
        print("  -> that CA (or its root) must be in the bundle you pass as SSL_CERT_FILE", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001
        print(f"  (could not read the server certificate: {type(exc).__name__}: {exc})", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
