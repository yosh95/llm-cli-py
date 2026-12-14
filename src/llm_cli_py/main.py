"""Main CLI entry point for llm-cli-py.

This module is the composition root: it reads the environment, builds the
client/session/tool graph and hands control to the interactive loop. Component
configuration (model, API URL/key) is passed in explicitly rather than read from
``os.environ`` inside the components themselves.

It is also the one place that looks at the filesystem for what the run starts
with: ``LLM_CLI.md``, the project's own instructions, is read here (once) and
handed to the client as the system message.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from datetime import datetime

from prompt_toolkit import PromptSession

from . import __version__, project_file
from .consts import (
    DEFAULT_API_URL,
    ENV_API_KEY,
    ENV_API_URL,
    ENV_LOG_DIR,
    ENV_MODEL,
)
from .providers.llm_api import LlmApiClient
from .session.interactive import make_prompt_session, run_interactive
from .session.session import ActiveSession, SessionContext
from .session.transcript import ConversationLog
from .sources import build_prompt
from .tools import PYTHON_TOOL_DESCRIPTION, PYTHON_TOOL_SCHEMA, ToolRegistry, execute_python
from .ui import display as ui_display
from .utils.clock import Clock
from .utils.fileio import UNUSABLE_PATH


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="llm-cli-py",
        description="Unified OpenAI-Compatible CLI for AI Agents (Python Edition)",
    )

    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    parser.add_argument(
        "-s",
        "--source",
        action="append",
        dest="sources",
        default=[],
        help="Prompt text, passed to the model verbatim. Can be repeated.",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        metavar="PROMPT",
        help="Prompt text (equivalent to a trailing -s argument).",
    )
    parser.add_argument(
        "-m",
        "--model",
        help=f"Model to use (e.g., gpt-4o). Also read from {ENV_MODEL} env var.",
    )
    parser.add_argument(
        "--api-url",
        help=f"API URL. Overrides {ENV_API_URL} env var (e.g. {DEFAULT_API_URL}).",
    )
    parser.add_argument(
        "--api-key",
        help=f"API key. Overrides {ENV_API_KEY} env var.",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        dest="no_thinking",
        help=(
            "Ask the model not to think before answering: sends "
            'reasoning_effort="none" with every request. For models that reason '
            "by default, which is the slow part of a turn."
        ),
    )
    return parser


def _prompt_session_or_none() -> PromptSession[str] | None:
    """Build the prompt session, or report why not and do without.

    This is the one step that can fail for reasons outside the CLI's control:
    ``LLM_CLI_PROMPT_HISTORY_FILE`` may name a file whose directory cannot be
    created, or lie in a read-only place. History is a convenience -- a prompt
    without it still works -- so the failure is reported and the caller falls
    back to the default session.
    """
    try:
        return make_prompt_session()
    except UNUSABLE_PATH as e:
        ui_display.report_error(f"Could not open the prompt history file: {e}")
        ui_display.report_info("Continuing in memory; the arrow keys will not outlive this run.")
        return None


def _conversation_log_or_none() -> ConversationLog | None:
    """Build the log for ``LLM_CLI_LOG_DIR``, or ``None`` when unset.

    Unset is the default and means no file is written at all. When set, the
    directory is prepared here -- created if needed, and this run's file opened
    in it -- so a path that cannot be used says so at startup rather than at the
    end of the first turn; the log then disables itself and the run continues
    without it.

    Nothing already in the directory is read: this run adds a file of its own, so
    a long history of logged runs costs nothing here, and nothing of them reaches
    the conversation -- the run starts empty.
    """
    configured = os.environ.get(ENV_LOG_DIR, "").strip()
    if not configured:
        return None

    try:
        log = ConversationLog(configured, started_at=datetime.now())
        log.prepare()
    except UNUSABLE_PATH as e:
        ui_display.report_error(f"Could not use the conversation log directory {configured!r}: {e}")
        ui_display.report_info("Continuing without a log.")
        return None

    return None if log.disabled else log


def initialize_tools() -> ToolRegistry:
    """Initialize and register all tools.

    Returns:
        A ToolRegistry with all built-in tools registered.
    """
    registry = ToolRegistry()

    registry.register(
        "execute_python",
        PYTHON_TOOL_DESCRIPTION,
        PYTHON_TOOL_SCHEMA,
        execute_python,
    )

    return registry


def _configure_streams() -> None:
    """Never die on an unencodable character: replace instead of raising.

    Keeps the CLI usable on consoles whose encoding (e.g. cp932 on Japanese
    Windows) cannot represent every emitted character, and removes any
    dependency on PYTHONIOENCODING being set in the environment. Streams that
    cannot be reconfigured (captured/embedded ones have no ``reconfigure``) are
    left alone.
    """
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]


def main() -> None:
    """Main entry point.

    One thing is read from the filesystem before anything else is built: the
    project instructions (``LLM_CLI.md``, see :mod:`llm_cli_py.project_file`),
    which become the conversation's system message. Nothing else is injected --
    no other prompt is added to what the user sends.
    """
    _configure_streams()
    # The session starts here: stamps and durations are read from this clock from
    # now on, so the uptime shown on every rule counts from this moment. The same
    # clock measures requests and tool runs, which is what the log records, so
    # the on-screen durations and the logged ones are the same numbers.
    clock = Clock()
    ui_display.configure_clock(clock)

    parser = build_parser()
    args = parser.parse_args()

    # ── Resolve API URL / API key ─────────────────────────────────
    # Priority: 1) --api-url, 2) LLM_CLI_API_URL env
    api_url = (args.api_url or os.environ.get(ENV_API_URL, "")).strip()
    if not api_url:
        ui_display.report_error(
            f"{ENV_API_URL} is not set. "
            "Please set it:\n"
            f"  export {ENV_API_URL}={DEFAULT_API_URL}\n"
            "Or use the --api-url CLI flag."
        )
        sys.exit(1)

    # API key is optional (e.g., local Ollama instances do not require one)
    # Priority: 1) --api-key, 2) LLM_CLI_API_KEY env
    api_key = (args.api_key or os.environ.get(ENV_API_KEY, "")).strip()

    # ── Resolve model and prompt text ──────────────────────────────
    # Priority for the model: 1) -m/--model, 2) LLM_CLI_MODEL env
    model = args.model or os.environ.get(ENV_MODEL, "")
    # -s values and trailing words are all prompt text, sent verbatim.
    prompt = build_prompt(args.sources, args.prompt)

    # ── Project instructions (LLM_CLI.md) ──────────────────────────
    # The nearest LLM_CLI.md from the current directory upwards, read once here:
    # it becomes the conversation's system message, so it is sent ahead of every
    # turn without being part of any of them. No file (or an empty one) means no
    # system message at all.
    instructions = project_file.load()
    if instructions is not None:
        ui_display.report_info(f"Loading project instructions from {instructions.path}")

    # ── Initialize tools ───────────────────────────────────────────
    tool_registry = initialize_tools()

    # ── Initialize LLM client and run session ────────────────────────
    client = LlmApiClient(
        model=model,
        api_url=api_url,
        api_key=api_key,
        instructions=instructions.text if instructions is not None else "",
        no_thinking=args.no_thinking,
        timer_factory=clock.timer,
    )
    ctx = SessionContext(
        tool_registry=tool_registry,
    )
    # ── Optional conversation log ──────────────────────────────────
    # Unset LLM_CLI_LOG_DIR means no file; when set, this run gets a file of its
    # own in that directory and appends to it as the conversation grows, tool
    # calls included, so an interrupted run still leaves what had been recorded
    # and the runs already logged keep their files untouched.
    log = _conversation_log_or_none()
    if log is not None:
        client.observe(log)

    session = ActiveSession(client, ctx)
    try:
        run_interactive(session, prompt, _prompt_session_or_none())
    finally:
        # The file stays usable without this -- every line is flushed as it is
        # written -- but closing it says the run is over rather than leaving the
        # descriptor to the interpreter's exit.
        if log is not None:
            log.close()


if __name__ == "__main__":
    main()
