"""Entry point for `python -m mcp_physio` and `mcp-physio` CLI."""

import argparse

from mcp_physio import __version__
from mcp_physio.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mcp-physio",
        description="MCP server for multimodal physiological signal analysis.",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="Working directory for output files (default: ~/.mcp-physio/work)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args()

    import asyncio

    from mcp_physio.workdir import set_workdir

    if args.workdir:
        set_workdir(args.workdir)

    server = create_server()

    from mcp.server.stdio import stdio_server

    async def run() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    asyncio.run(run())


if __name__ == "__main__":
    main()
