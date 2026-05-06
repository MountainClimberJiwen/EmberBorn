#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import ssl
import sys
import urllib.error
import urllib.request


def build_url(args: argparse.Namespace) -> str:
    if args.url:
        return args.url
    path = args.path if args.path.startswith("/") else f"/{args.path}"
    return f"{args.scheme}://{args.host}:{args.port}{path}"


def auth_header(user: str | None) -> dict[str, str]:
    if not user:
        return {}
    token = base64.b64encode(user.encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def ssl_context(insecure: bool) -> ssl.SSLContext | None:
    if not insecure:
        return None
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def http_get(url: str, args: argparse.Namespace) -> int:
    headers = auth_header(args.user)
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=args.timeout, context=ssl_context(args.insecure)) as resp:
            body = resp.read(args.limit)
            print(f"status: {resp.status} {resp.reason}")
            print(f"content-type: {resp.headers.get('content-type', '')}")
            print(body.decode("utf-8", errors="replace"))
            return 0
    except urllib.error.HTTPError as e:
        body = e.read(args.limit)
        print(f"status: {e.code} {e.reason}")
        print(f"content-type: {e.headers.get('content-type', '')}")
        print(body.decode("utf-8", errors="replace"))
        return 1


async def ws_probe(url: str, args: argparse.Namespace) -> int:
    try:
        import websockets
    except ImportError:
        print("missing dependency: pip install websockets", file=sys.stderr)
        return 2

    headers = auth_header(args.user)
    payload = json.loads(args.json)
    async with websockets.connect(
        url,
        additional_headers=headers or None,
        ssl=ssl_context(args.insecure),
        open_timeout=args.timeout,
        ping_interval=None,
        max_size=20 * 1024 * 1024,
    ) as ws:
        print("connected")
        await ws.send(json.dumps(payload, ensure_ascii=False))
        print(f"sent: {json.dumps(payload, ensure_ascii=False)}")
        for _ in range(args.messages):
            msg = await asyncio.wait_for(ws.recv(), timeout=args.timeout)
            print(f"recv: {msg}")
            try:
                if json.loads(msg).get("type") in {"done", "error"}:
                    break
            except json.JSONDecodeError:
                pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Tiny HTTP/WebSocket probe for OpenVoice services.")
    parser.add_argument("--url", help="full URL, e.g. http://127.0.0.1:8011/health")
    parser.add_argument("--scheme", default="http", help="http/https/ws/wss when --url is not used")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--path", default="/health")
    parser.add_argument("--user", help="basic auth as username:password")
    parser.add_argument("--insecure", action="store_true", help="skip TLS verification for https/wss")
    parser.add_argument("--json", default="{}", help="JSON payload for ws/wss")
    parser.add_argument("--messages", type=int, default=3, help="max WebSocket messages to print")
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--limit", type=int, default=2000, help="max HTTP response bytes to print")
    args = parser.parse_args()

    url = build_url(args)
    print(f"url: {url}")
    if url.startswith(("ws://", "wss://")):
        return asyncio.run(ws_probe(url, args))
    return http_get(url, args)


if __name__ == "__main__":
    raise SystemExit(main())
