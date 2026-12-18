"""Typed result classes for tool execution.

A tool returns one of :class:`ExecResult` / :class:`ToolError`, and those two
classes own what the CLI does with such a value for the model and for the
transcript: ``as_tool_content`` produces the JSON string recorded for the model,
``as_display_lines`` the plain-text lines of the transcript, and ``ok`` says
whether the run succeeded -- which is what decides a colour in ``ui.display``,
without this module needing to know that colours exist.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


def _indent_lines(text: str, prefix: str) -> list[str]:
    """Split ``text`` into stripped lines, each indented with ``prefix``."""
    return [f"{prefix}{line}" for line in text.rstrip().splitlines()]


@dataclass
class ExecResult:
    """Result of Python code execution in a subprocess.

    Fields:
        stdout: Standard output from the executed code.
        stderr: Standard error from the executed code.
        exit_code: Exit code (0 = success, non-zero = error, -1 = exception).
        stdout_file: Path holding the *whole* of stdout when it was too long to
            send back, else ``None``. The text in ``stdout`` then says how much
            was omitted and names this same path, and the model can read the
            rest from it in a later call.
        stderr_file: The same for stderr.
    """

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    stdout_file: str | None = None
    stderr_file: str | None = None

    @property
    def ok(self) -> bool:
        """Whether the code ran and exited zero."""
        return self.exit_code == 0

    def to_dict(self) -> dict[str, object]:
        """Return this result as a JSON-serialisable payload."""
        payload: dict[str, object] = {
            "stdout": self.stdout,
            "stderr": self.stderr,
            "exit_code": self.exit_code,
        }
        # Only present when an output was too long for the model to be sent
        # whole: a result the model is meant to read as it stands has no file
        # to go and read.
        if self.stdout_file is not None:
            payload["stdout_file"] = self.stdout_file
        if self.stderr_file is not None:
            payload["stderr_file"] = self.stderr_file
        return payload

    def as_display_lines(self) -> list[str]:
        """Return this result as display lines for the terminal."""
        lines = [f"Exit code: {self.exit_code}"]
        if self.stdout.strip():
            lines.append("[stdout]")
            lines.extend(_indent_lines(self.stdout, "  "))
        if self.stderr.strip():
            lines.append("[stderr]")
            lines.extend(_indent_lines(self.stderr, "  "))
        return lines

    def as_tool_content(self) -> str:
        """Return the JSON string recorded as this turn's tool message."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class ToolError:
    """Represents a tool execution error.

    When a tool encounters an error (missing API key, network failure,
    etc.), it returns a ToolError.
    """

    error: str

    @property
    def ok(self) -> bool:
        """A tool error is never a success."""
        return False

    def to_dict(self) -> dict[str, str]:
        """Return this error as a JSON-serialisable payload."""
        return {"error": self.error}

    def as_display_lines(self) -> list[str]:
        """Return this error as display lines for the terminal."""
        return [f"Error: {self.error}"]

    def as_tool_content(self) -> str:
        """Return the JSON string recorded as this turn's tool message."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


ToolResult = ExecResult | ToolError
"""Union type for all possible tool execution results."""


def normalise_tool_result(result: object) -> ToolResult:
    """Coerce whatever a tool returned into an :class:`ExecResult`/``ToolError``.

    Tools are declared as ``Callable[..., ToolResult]``; a tool returning some
    other type is a programming error. Rather than silently reinterpreting the
    value as a successful result (or letting a later attribute access crash on
    a string), it is turned into an explicit :class:`ToolError` so the model
    sees a clear, structured failure.
    """
    if isinstance(result, (ExecResult, ToolError)):
        return result
    return ToolError(error=f"Tool returned an invalid result type: {type(result).__name__}")
