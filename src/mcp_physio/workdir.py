"""Session-scoped working directory management."""

import uuid
from pathlib import Path

_workdir: Path | None = None


def set_workdir(path: str | Path) -> None:
    """Override the default working directory."""
    global _workdir
    _workdir = Path(path).expanduser().resolve()
    _workdir.mkdir(parents=True, exist_ok=True)


def get_workdir() -> Path:
    """Return the configured working directory, creating it if needed."""
    global _workdir
    if _workdir is None:
        _workdir = Path("~/.mcp-physio/work").expanduser()
    _workdir.mkdir(parents=True, exist_ok=True)
    return _workdir


def get_session_dir(session_id: str | None = None) -> Path:
    """Return a session-scoped subdirectory, creating a new session ID if not provided."""
    if session_id is None:
        session_id = str(uuid.uuid4())[:8]
    session_dir = get_workdir() / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    return session_dir


def resolve_output_path(filename: str, session_id: str | None = None) -> Path:
    """Resolve an output path within the session directory."""
    return get_session_dir(session_id) / filename
