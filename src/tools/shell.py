"""
Shell execution tool - executes shell commands with safety confirmation.
Enhanced with working directory and configurable timeout options.
"""

import errno
import os
import re
import shlex
import signal
import subprocess  # nosec B404
import sys
from pathlib import Path

from pydantic import BaseModel, Field

# Application install directory — allows read/write access similar to file_ops.
_APP_DIR: Path = Path(__file__).resolve().parent.parent.parent

# Extra allowed directories, populated from file_ops configuration at import time
# and kept in sync via the setter functions.
_extra_allowed_dirs: list[Path] = []


def _resolve_allowed_dirs() -> list[Path]:
    """Return the current list of allowed root directories for shell operations."""
    cwd = Path.cwd()
    dirs: list[Path] = [cwd, _APP_DIR]
    # Import locally to avoid circular dependency at module level
    from src.tools.file_ops import _extra_read_dirs, _extra_write_dirs  # noqa: PLC0415

    try:
        dirs.extend(_extra_write_dirs)
    except Exception:
        pass
    try:
        dirs.extend(_extra_read_dirs)
    except Exception:
        pass
    dirs.extend(_extra_allowed_dirs)
    return dirs


def _validate_working_directory(path: str) -> tuple[bool, str, Path | None]:
    """Validate that a working directory path is within allowed boundaries.

    Mirrors the directory containment logic from file_ops._validate_path
    but without file-specific checks (no symlink or ".." traversal blocking
    since shell operations naturally span the filesystem).
    """
    try:
        resolved = Path(path).resolve()
    except (OSError, PermissionError, RuntimeError):
        return False, f"Cannot resolve path: {path}", None

    allowed = _resolve_allowed_dirs()
    for root in allowed:
        try:
            resolved.relative_to(root)
            return True, "", resolved
        except ValueError:
            continue

    return (
        False,
        (
            f"Working directory '{path}' is outside allowed directories. "
            f"Shell operations are restricted to the current working directory "
            f"and application directory."
        ),
        None,
    )


class ShellCommandInput(BaseModel):
    """Input schema for shell command execution."""

    command: str = Field(
        description="The shell command to execute (e.g., 'ls -la', 'pwd', 'cat file.txt')",
    )
    working_directory: str | None = Field(
        default=None,
        description="Directory to execute the command in (default: current directory)",
    )
    timeout: int = Field(
        default=30,
        description="Command timeout in seconds (default: 30, max: 300)",
    )


def execute_shell_command(
    command: str,
    working_directory: str | None = None,
    timeout: int = 30,
) -> str:
    """
    Execute a shell command and return its output.

    WARNING: This tool can execute arbitrary shell commands. It requires
    user confirmation before execution (handled by the safety layer).

    Args:
        command: The shell command to execute
        working_directory: Directory to execute the command in (default: current directory)
        timeout: Command timeout in seconds (default: 30, max: 300)

    Returns:
        Command output (stdout) or error message (stderr)
    """
    if not command or not command.strip():
        return "Error: No command provided."

    # Block command-substitution syntax that can embed arbitrary code execution
    # (issue #1104). Variable expansion ($VAR) is still allowed.
    if "$(" in command:
        return (
            "Error: Command substitution via $() is blocked for security. "
            "Use a safe alternative or split the command into separate steps."
        )
    if "<(" in command:
        return (
            "Error: Command substitution via <() (process substitution) is blocked for security. "
            "Use a safe alternative or split the command into separate steps."
        )
    if "`" in command:
        return (
            "Error: Command substitution via backticks is blocked for security. "
            "Use a safe alternative or split the command into separate steps."
        )

    # Validate and clamp timeout
    timeout = min(max(1, timeout), 300)

    # Validate working directory
    cwd = None
    if working_directory:
        is_valid, error, resolved = _validate_working_directory(working_directory)
        if not is_valid:
            return f"Error: {error}"
        if resolved is None:
            return "Error: Could not resolve working directory"
        if not resolved.is_dir():
            return f"Error: Working directory does not exist: {resolved}"
        cwd = str(resolved)

    try:
        # Create a minimal, sanitized environment to prevent secrets leakage (issue #1239)
        # Use tempfile.gettempdir() for platform-agnostic temp path (avoids hardcoded /tmp)
        import tempfile

        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", tempfile.gettempdir()),
            "TERM": os.environ.get("TERM", "dumb"),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }

        # Detect shell metacharacters that require a real shell to interpret
        # (pipes, redirects, chaining, subshells, globs, env vars, etc.)
        _shell_meta = {"|", ">", "<", "&", ";", "`", "$", "(", ")", "*", "?", "~", "\\", "!", "#"}
        needs_shell = any(ch in command for ch in _shell_meta) or bool(
            re.search(r"\{[^}]*,[^}]*\}", command)
        )

        if needs_shell:
            # Use shell=True so pipes, redirects, etc. work correctly.
            # Safety is enforced by the confirmation prompt (requires_confirmation=True).
            proc = subprocess.Popen(  # nosec B602
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd,
                shell=True,  # nosec B602
                start_new_session=True,
                env=safe_env,
            )
        else:
            # Simple command — use shlex.split for cleaner execution
            try:
                cmd_parts = shlex.split(command)
            except ValueError:
                return "Error: Malformed command — unbalanced quotes or unsupported shell syntax."
            proc = subprocess.Popen(  # nosec B603
                cmd_parts,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd,
                start_new_session=True,
                env=safe_env,
            )

        # Stream output with a fixed-size ring buffer to prevent memory exhaustion (issue #1241)
        _MAX_OUTPUT_BYTES = 50_000

        # Use a custom class to capture output with a size limit
        # We read up to _MAX_OUTPUT_BYTES, then add truncation message if needed
        class LimitedOutput:
            def __init__(self, max_bytes: int) -> None:
                self.max_bytes = max_bytes
                self.buffer: list[str] = []
                self.truncated = False

            def write(self, text: str) -> int:
                if self.truncated:
                    return 0  # Already truncated, don't accept more
                # Check if adding this text would exceed the limit
                current = sum(len(c) for c in self.buffer)
                if current + len(text) > self.max_bytes:
                    # Truncate this chunk
                    remaining = self.max_bytes - current
                    if remaining > 0:
                        self.buffer.append(text[:remaining])
                    self.truncated = True
                    return remaining
                else:
                    self.buffer.append(text)
                    return len(text)

            def getvalue(self) -> str:
                return "".join(self.buffer)

            def flush(self) -> None:
                pass

        # Create custom file-like objects that enforce the size limit
        stdout_buf = LimitedOutput(_MAX_OUTPUT_BYTES)
        stderr_buf = LimitedOutput(_MAX_OUTPUT_BYTES)

        try:
            # Use a pipe with limited output
            proc = subprocess.Popen(  # nosec B602
                command if needs_shell else shlex.split(command),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=cwd,
                shell=needs_shell,
                start_new_session=True,
                env=safe_env,
            )

            # Read line by line with timeout
            # proc.stdout/stderr are already TextIOWrapper when text=True, so we can read directly
            stdout_reader = proc.stdout
            stderr_reader = proc.stderr
            assert stdout_reader is not None, "stdout reader should not be None"
            assert stderr_reader is not None, "stderr reader should not be None"

            # Read with timeout using select on the underlying file descriptors
            import select

            while True:
                readable, _, _ = select.select([stdout_reader, stderr_reader], [], [], timeout)
                if not readable:
                    # Timeout expired
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except OSError as e:
                        if e.errno == errno.ESRCH:
                            print(
                                f"Warning: Process group {proc.pid} no longer exists (ESRCH). "
                                "Grandchild processes may still be running.",
                                file=sys.stderr,
                            )
                        else:
                            print(
                                f"Warning: os.killpg failed for process group {proc.pid}: {e}",
                                file=sys.stderr,
                            )
                    proc.wait()
                    return f"Error: Command execution timed out after {timeout} seconds"

                for stream in readable:
                    line = stream.readline()
                    if line:
                        if stream is stdout_reader:
                            stdout_buf.write(line)
                        else:
                            stderr_buf.write(line)

                if proc.poll() is not None:
                    # Process finished, read any remaining
                    while True:
                        line = stdout_reader.readline()
                        if not line:
                            break
                        stdout_buf.write(line)
                    while True:
                        line = stderr_reader.readline()
                        if not line:
                            break
                        stderr_buf.write(line)
                    break

            proc.wait()
            stdout = stdout_buf.getvalue()
            stderr = stderr_buf.getvalue()

        except subprocess.TimeoutExpired:
            # Kill the entire process group so grandchild processes are cleaned up
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError as e:
                # ESRCH means the process group doesn't exist anymore
                if e.errno == errno.ESRCH:
                    print(
                        f"Warning: Process group {proc.pid} no longer exists (ESRCH). "
                        "Grandchild processes may still be running.",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"Warning: os.killpg failed for process group {proc.pid}: {e}",
                        file=sys.stderr,
                    )
            proc.wait()
            return f"Error: Command execution timed out after {timeout} seconds"

        # Combine stdout and stderr
        output = stdout if stdout else ""
        if stderr:
            output += stderr
        if proc.returncode != 0:
            output += f"\n[exit code: {proc.returncode}]"

        # Add truncation message if LimitedOutput truncated (meaning output exceeded _MAX_OUTPUT_BYTES)
        _SAFETY_CAP = 50_000
        if stdout_buf.truncated or stderr_buf.truncated:
            # The LimitedOutput truncated the output, so we need to add the truncation message
            # Note: LimitedOutput truncated at exactly _MAX_OUTPUT_BYTES, so we calculate what was truncated
            # The total was at least _MAX_OUTPUT_BYTES + whatever was in the last chunk we read
            # For simplicity, we report how much was truncated from the original 50K cap
            total_original = _MAX_OUTPUT_BYTES + 1  # At least 50K + 1 was produced
            if stdout_buf.truncated and stderr_buf.truncated:
                total_original = len(stdout) + len(stderr)
            elif stdout_buf.truncated:
                total_original = len(stdout)
            else:
                total_original = len(stderr)

            truncated_count = total_original - _SAFETY_CAP
            half = _SAFETY_CAP // 2
            # Reconstruct with truncation message
            if stdout_buf.truncated:
                output = (
                    stdout[:half]
                    + f"\n\n[... {truncated_count:,} chars truncated ...]\n\n"
                    + stdout[-half:]
                )
            else:
                output = (
                    stderr[:half]
                    + f"\n\n[... {truncated_count:,} chars truncated ...]\n\n"
                    + stderr[-half:]
                )

        if output.strip():
            return output
        if proc.returncode != 0:
            return f"Command failed with no output (exit code: {proc.returncode})"
        return f"Command executed successfully (exit code: {proc.returncode})"

    except FileNotFoundError:
        cmd_name = command.split()[0] if command.split() else command
        return f"Error: Command not found: {cmd_name}"
    except PermissionError:
        return "Error: Permission denied executing command"
    except Exception as e:  # noqa: BLE001
        return f"Error executing command ({type(e).__name__}): {e}"


# Tool metadata for registry
TOOL_CONFIG = {
    "name": "execute_shell_command",
    "description": (
        "Execute a shell command on the system. Use this to run terminal commands like "
        "'ls', 'pwd', 'cat file.txt', 'git status', etc. "
        "Set timeout appropriately for the command: quick commands ~10s, "
        "downloads/builds/installs 120–300s. Default is 30s — commands that "
        "exceed it are killed. Do NOT retry a timed-out command with the same "
        "timeout; increase it instead."
    ),
    "input_schema": ShellCommandInput,
    "requires_confirmation": True,  # Flagged as sensitive
}

__all__ = ["execute_shell_command", "ShellCommandInput", "TOOL_CONFIG"]
