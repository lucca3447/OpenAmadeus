#!/usr/bin/env python3
"""OpenAmadeus first-party MCP server entrypoint (`amadeus-mcp`, `mcp >= 2.3.0`).

Default transport: stdio (for Claude Code, Cursor, Antigravity — zero open ports).
Optional transport: --transport streamable-http --host 127.0.0.1 --port 8765
  (stateless_http=True, loopback-only, 256-bit Bearer token from DATA_DIR/mcp_server.token).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.services.mcp.amadeus_server import (  # noqa: E402
    build_amadeus_mcp_server,
    build_loopback_http_app,
    ensure_http_bearer_token,
    is_loopback_host,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAmadeus external MCP server (amadeus-mcp).")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport (default: stdio).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host for streamable-http (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Loopback bind port for streamable-http (default: 8765).",
    )
    args = parser.parse_args()

    mcp_server = build_amadeus_mcp_server()
    if args.transport == "stdio":
        mcp_server.run(transport="stdio")
        return

    if not is_loopback_host(args.host):
        sys.stderr.write("Refusing non-loopback host for amadeus-mcp streamable-http.\n")
        sys.exit(2)

    import uvicorn

    token = ensure_http_bearer_token()
    guarded_app = build_loopback_http_app(mcp_server, token)
    uvicorn.run(guarded_app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
