"""Terminal Window Spawning for Umbrella Terminal.

When the MCP server starts (from IDE), spawn a visible terminal window
on the user's desktop that shows the rich UI with live query stream.

The MCP server and UI window communicate via a log file that the UI tails.
"""

import os
import sys
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional
from datetime import datetime


# =============================================================================
# EVENT LOG (IPC between MCP server and UI window)
# =============================================================================

class EventLog:
    """
    Simple file-based event log for IPC between MCP server and UI.

    MCP server writes events → UI window tails and displays.
    Uses a temp file that both processes can access.
    """

    def __init__(self, log_path: Optional[Path] = None):
        if log_path:
            self.log_path = log_path
        else:
            # Create temp file in user's temp directory
            temp_dir = Path(tempfile.gettempdir())
            self.log_path = temp_dir / "umbrella_terminal_events.jsonl"

        # Ensure file exists
        self.log_path.touch(exist_ok=True)

    def write_event(self, event_type: str, data: dict):
        """Write an event to the log."""
        event = {
            "timestamp": datetime.now().isoformat(),
            "type": event_type,
            "data": data,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def read_events(self, after_line: int = 0):
        """Read events from the log (for UI to consume)."""
        events = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= after_line and line.strip():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        return events

    def clear(self):
        """Clear the log file."""
        self.log_path.write_text("")

    def tail(self, callback, poll_interval: float = 0.1):
        """Tail the log file, calling callback for each new event."""
        last_pos = 0
        while True:
            try:
                with open(self.log_path, "r", encoding="utf-8") as f:
                    f.seek(last_pos)
                    new_lines = f.readlines()
                    last_pos = f.tell()

                for line in new_lines:
                    if line.strip():
                        try:
                            event = json.loads(line)
                            callback(event)
                        except json.JSONDecodeError:
                            pass

                time.sleep(poll_interval)

            except KeyboardInterrupt:
                break
            except Exception:
                time.sleep(poll_interval)


# Global event log
_event_log: Optional[EventLog] = None


def get_event_log() -> EventLog:
    """Get or create global event log."""
    global _event_log
    if _event_log is None:
        _event_log = EventLog()
    return _event_log


# =============================================================================
# WINDOW SPAWNING
# =============================================================================

def get_terminal_script_path() -> Path:
    """Get path to the UI runner script."""
    return Path(__file__).parent / "ui_runner.py"


def spawn_terminal_window() -> Optional[subprocess.Popen]:
    """
    Spawn a new terminal window running the Umbrella UI.

    Returns the subprocess handle, or None if spawning failed.
    """
    # Get the event log path to pass to the UI
    event_log = get_event_log()

    # Build the command to run in the new terminal
    python_exe = sys.executable
    module_dir = Path(__file__).parent

    # Command to run the UI in tail mode
    ui_cmd = f'"{python_exe}" -c "from umbrella_terminal.ui_runner import run_ui; run_ui(r\'{event_log.log_path}\')"'

    try:
        if sys.platform == "win32":
            # Windows: Open new cmd window
            # Using 'start' command to open a new window
            proc = subprocess.Popen(
                f'start "Umbrella Terminal" cmd /k {ui_cmd}',
                shell=True,
                cwd=str(module_dir),
            )
            return proc

        elif sys.platform == "darwin":
            # macOS: Open new Terminal.app window
            apple_script = f'''
            tell application "Terminal"
                do script "cd {module_dir} && {ui_cmd}"
                activate
            end tell
            '''
            proc = subprocess.Popen(
                ["osascript", "-e", apple_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return proc

        else:
            # Linux: Try common terminal emulators
            terminals = [
                ["gnome-terminal", "--", "bash", "-c", ui_cmd],
                ["konsole", "-e", "bash", "-c", ui_cmd],
                ["xterm", "-e", ui_cmd],
            ]

            for term_cmd in terminals:
                try:
                    proc = subprocess.Popen(
                        term_cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        cwd=str(module_dir),
                    )
                    return proc
                except FileNotFoundError:
                    continue

            return None

    except Exception as e:
        # Log error but don't crash - MCP server can run without UI window
        print(f"Warning: Could not spawn terminal window: {e}", file=sys.stderr)
        return None


# =============================================================================
# EVENT EMITTERS (for MCP server to call)
# =============================================================================

def emit_startup(mode: str, api_url: str = None):
    """Emit startup event."""
    get_event_log().write_event("startup", {
        "mode": mode,
        "api_url": api_url,
        "version": "0.1.0",
    })


def emit_connecting(service: str, url: str = None):
    """Emit connecting event."""
    get_event_log().write_event("connecting", {
        "service": service,
        "url": url,
    })


def emit_connected(service: str, status_code: int, response_time_ms: int, detail: str = None):
    """Emit connected event."""
    get_event_log().write_event("connected", {
        "service": service,
        "status_code": status_code,
        "response_time_ms": response_time_ms,
        "detail": detail,
    })


def emit_error(service: str, message: str):
    """Emit error event."""
    get_event_log().write_event("error", {
        "service": service,
        "message": message,
    })


def emit_ready(tool_count: int):
    """Emit ready event."""
    get_event_log().write_event("ready", {
        "tool_count": tool_count,
    })


def emit_query_start(tool: str, params: dict):
    """Emit query start event."""
    get_event_log().write_event("query_start", {
        "tool": tool,
        "params": params,
    })


def emit_query_progress(stage: str, detail: str = None, time_ms: int = None, rows: int = None):
    """Emit query progress event."""
    get_event_log().write_event("query_progress", {
        "stage": stage,
        "detail": detail,
        "time_ms": time_ms,
        "rows": rows,
    })


def emit_query_end(success: bool, summary: str = None, size_kb: float = None, total_ms: int = None, error: str = None):
    """Emit query end event."""
    get_event_log().write_event("query_end", {
        "success": success,
        "summary": summary,
        "size_kb": size_kb,
        "total_ms": total_ms,
        "error": error,
    })
