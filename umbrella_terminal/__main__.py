"""Run Umbrella Terminal.

Modes:
    API (default): All requests go through Terminal API
    DIRECT: Direct database access (dev only)

Usage:
    python -m umbrella_terminal           # Interactive CLI with banner
    python -m umbrella_terminal --serve   # CLI + start MCP server
    python -m umbrella_terminal --quiet   # MCP server only (for IDE)
    python -m umbrella_terminal --spawn   # Spawn UI window + MCP server
"""

import os
import sys
import logging

# Setup logging
logging.basicConfig(
    level=logging.DEBUG,
    format='[%(asctime)s] %(name)s - %(levelname)s - %(message)s',
    stream=sys.stderr
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    logger.debug("=== UMBRELLA TERMINAL STARTUP ===")
    logger.debug(f"Python: {sys.version}")
    logger.debug(f"CWD: {os.getcwd()}")

    # Parse quick args
    args = sys.argv[1:]
    logger.debug(f"Args: {args}")

    quiet_mode = "--quiet" in args or "-q" in args
    spawn_mode = "--spawn" in args
    serve_mode = "--serve" in args or "-s" in args

    logger.debug(f"Mode: quiet={quiet_mode}, spawn={spawn_mode}, serve={serve_mode}")

    # Determine which server to use based on mode
    from .config import get_config, TerminalMode
    config = get_config()

    logger.debug(f"Config mode: {config.mode}")
    logger.debug(f"Terminal API URL: {config.terminal_api_url}")
    if config.terminal_api_key:
        logger.debug(f"Terminal API Key: SET ({config.terminal_api_key[:20]}...)")
    else:
        logger.debug(f"Terminal API Key: NOT SET")

    if quiet_mode:
        # Silent MCP server mode (for IDE integration)
        # Spawn UI window in a separate terminal if requested
        if spawn_mode:
            from .window import spawn_terminal_window, get_event_log
            # Clear event log
            get_event_log().clear()
            # Spawn the UI window
            spawn_terminal_window()

        # Run appropriate server based on mode
        if config.is_api_mode():
            from .server_api import mcp, startup
            startup()
            mcp.run()
        else:
            from .server import mcp
            mcp.run()

    else:
        # Interactive CLI with banner
        # Enable instrumented mode for rich UI logging
        os.environ["UMBRELLA_INSTRUMENTED"] = "1"

        from .cli import main as cli_main
        cli_main()


if __name__ == "__main__":
    main()
