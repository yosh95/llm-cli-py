"""Python execution tool - runs Python code in a subprocess."""

import ast
import atexit
import codecs
import contextlib
import itertools
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from ..consts import DEFAULT_CHILD_PYTHON
from ..utils import terminal
from .types import ExecResult, ToolError

ENV_PYTHON_EXEC = "LLM_CLI_PYTHON_EXEC"
"""Environment variable overriding the interpreter used to run tool code.

The CLI may be installed in an isolated environment (e.g. ``uv tool install``
or ``pipx``) whose interpreter is *not* the one a user's ``python3`` resolves
to. The tool code should run with the same interpreter as the CLI itself, so
``execute_python`` prefers this override first, then ``sys.executable``, and
only falls back to ``python3`` if the CLI process has no usable interpreter
(e.g. under some embedded/frozen builds).
"""

ENV_MAX_OUTPUT_CHARS = "LLM_CLI_TOOL_OUTPUT_CHARS"
"""Environment variable capping how much of a stream is returned to the model.

Read at call time, like everything else here: a session that sets it takes
effect on its next call. The value is a number of characters per stream
(stdout and stderr each) and ``0`` means no limit at all.
"""

DEFAULT_MAX_OUTPUT_CHARS = 10_000
"""How many characters of each stream come back with a tool result.

The run itself has no time limit, but its *output* has one, and for a reason
that does not apply to a run that takes long: a run that takes long is watched
(the status line ticks, Ctrl+C ends it), while an output that is too long for
the model's context fails at the API, and the failure is not the end of the
turn only -- the tool result is already part of the conversation, so every
later request of the session carries the same oversized message and fails the
same way. The cap is what keeps one talkative print() from ending the session.

What is cut is not thrown away: the whole of it is kept in a file whose path
the result names (see :func:`_read_back`), so the model can read the rest in
a later call, exactly as it would have read the output itself.
"""

_READ_CHUNK_BYTES = 1 << 16
"""How much of a stream is read at a time when it is read back, in bytes."""

_SCRATCH_PREFIX = "llm-cli-py-tools-"
"""Prefix of the directory outputs that did not fit are kept in."""


_CHILD_ENCODING = "utf-8"
"""Encoding the child's output is read and decoded with.

The CLI may run where the locale is not UTF-8 (cp932 on Japanese Windows, say),
so the child is told to write UTF-8 (``PYTHONIOENCODING``) and the bytes it left
in the output file are decoded with this. Undecodable bytes are replaced rather
than raised: a tool result that fails to decode is worse than one with a stray
character in it.
"""

_CHILD_ERRORS = "replace"
"""How undecodable bytes in the child's output are handled (see above)."""

_CHILD_STDIN = subprocess.DEVNULL
"""What the child's stdin is opened on: nothing, so it never touches the terminal.

The child used to inherit this process's stdin, and with it the terminal: it
could read the user's keystrokes out from under the prompt, and it could put the
terminal into raw mode -- which it then left that way, because tool code has no
reason to know it changed anything. A raw terminal has ``ISIG`` off, so Ctrl+C
stops being a signal: neither the CLI nor the shell it returned to reacted to the
key any more, and Ctrl+Z (a byte too) was no help either.

``DEVNULL`` is an open file, so code that reads stdin sees end-of-input rather
than an error, and the child holds no descriptor on the terminal at all. That
last part is what makes the guarantee hold even for a run the CLI ends with
``SIGKILL``, where the child gets no chance to put anything back -- and none of
it is needed to run a script, whose input comes from the code, not the keyboard.
"""

_SHELL_META = {">", "<", "|", "2>&1", "2>", "1>", ">>", "2>>", ";", "&", "`", "$("}
"""Tokens that mean something to a shell but are inert inside an argv list.

Used only to make the refusal message concrete: the mere presence of one of
these is not by itself harmful (see ``_check_shell_true_with_list``).
"""


def _resolve_child_python() -> str:
    """Return the interpreter used to execute tool code.

    Preference order: ``LLM_CLI_PYTHON_EXEC`` override, the running interpreter
    (``sys.executable``), then ``python3`` on ``PATH``. The CLI runs tool code
    with *its own* interpreter so the tool sees the same installed packages.
    """
    override = os.environ.get(ENV_PYTHON_EXEC, "").strip()
    if override:
        return override
    if sys.executable:
        return sys.executable
    found = shutil.which(DEFAULT_CHILD_PYTHON)
    if found:
        return found
    msg = (
        "No Python interpreter available to run tool code: "
        "sys.executable is empty and 'python3' was not found on PATH."
    )
    raise RuntimeError(msg)


def _shell_dropped_argument(arguments: list[ast.expr]) -> str | None:
    """Name the argument a shell would ignore, for the refusal message, or ``None``.

    ``shell=True`` uses the command string -- the list's first element -- and
    ignores everything after it, so those are the arguments worth quoting back:
    preferring one carrying a shell metacharacter, whose loss is least obvious.
    ``None`` means there is no readable string to point at.
    """
    dropped = arguments[1:] or arguments
    literals = [
        element.value
        for element in dropped
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
    ]
    return next(
        (text for text in literals if any(meta in text for meta in _SHELL_META)),
        literals[0] if literals else None,
    )


def _check_shell_true_with_list(code: str) -> str | None:
    """Return an explanation if ``code`` calls subprocess with ``shell=True`` and an argv list.

    That combination is almost always a mistake: ``shell=True`` hands ``argv[0]``
    to the shell as a command *string* and ignores the remaining list elements,
    so ``subprocess.run(["cmd", "2>&1"], shell=True)`` runs ``cmd`` alone -- the
    argument the code meant to pass is silently dropped. (The command string may
    also be a command the shell resolves from ``PATH`` rather than the program
    named in the list.) The process does not hang; it simply does not do what
    the call site says, which is silent enough to be worth refusing while the
    agent can still see the reason.

    What this check deliberately does not do: judge individual strings for shell
    metacharacters. ``&``, ``|`` and friends appear in perfectly ordinary
    arguments (URL query strings, log formats), and a list element is not run by
    a shell at all unless the whole command is one string.

    The list itself is not rejected: a code string is the only argument, exactly
    as the subprocess docs recommend.

    Returns:
        A human-readable refusal, or ``None`` when nothing of the sort is found.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    class _Checker(ast.NodeVisitor):
        """Report the first refused ``subprocess`` call of the shape this check exists for."""

        def __init__(self) -> None:
            self.error: str | None = None

        def visit_Call(self, node: ast.Call) -> None:
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "subprocess"
                and func.attr in ("run", "Popen", "call", "check_call", "check_output")
            ):
                has_shell_true = any(
                    kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                    for kw in node.keywords
                )
                first_arg = node.args[0] if node.args else None
                if has_shell_true and isinstance(first_arg, ast.List):
                    dropped = _shell_dropped_argument(first_arg.elts)
                    shown = repr(dropped) if dropped is not None else "a non-literal argument"
                    lineno = getattr(node, "lineno", "?")
                    self.error = (
                        f"[L{lineno}] subprocess.{func.attr}(..., shell=True) was NOT run\n"
                        f"  Problem: shell=True takes one command *string*, so the "
                        f"remaining list items are ignored\n"
                        f"           ({shown} would be dropped or mishandled)\n"
                        f"  Result: the command runs differently from what the code says "
                        f"(it does not hang)\n"
                        f"  BAD: subprocess.run(['cmd', '--flag'], shell=True)\n"
                        f"  GOOD: subprocess.run(['cmd', '--flag'])\n"
                        f"        subprocess.run('cmd --flag', shell=True)  # "
                        f"single string, if a shell is really wanted\n"
                    )
                    return
            self.generic_visit(node)

    c = _Checker()
    c.visit(tree)
    return c.error


@contextlib.contextmanager
def _collect() -> Iterator[tuple[BinaryIO, BinaryIO]]:
    """Yield two files the child's stdout and stderr can be written to.

    A **file**, not a pipe, for one reason: tool code is allowed to leave a
    process running behind it -- ``subprocess.Popen(..., start_new_session=True)``
    is the documented way to start something and return -- and a pipe cannot
    tell that apart from code that is still working. ``communicate()`` reads to
    EOF, EOF never arrives while *any* descendant holds the write end, so a call
    whose code had already finished waited out the detached process anyway: a
    one-line "start it and return" took as long as the job it started.

    A file has neither problem. Writes to it never block, so a job that prints
    megabytes cannot fill a buffer and stall itself, and reading it happens once
    the child itself has exited -- what a process the child left behind does
    afterwards is not this call's to wait for.

    Two files rather than one because stdout and stderr are reported
    separately; the child is not asked to interleave them.
    """
    with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
        yield out_file, err_file


@dataclass(frozen=True)
class _CappedStream:
    """What one of the child's streams contributes to a tool result.

    Attributes:
        text: The text returned to the model -- the whole of it, or the head
            and tail around a marker naming the file the rest is kept in.
        total_chars: How much the child actually wrote, in characters.
        path: The file holding the whole stream when it was too long, else
            ``None``. The path is also named in the marker inside ``text``, so
            the model can read the rest in a later call.
    """

    text: str
    total_chars: int
    path: Path | None = None


_scratch_dir: Path | None = None
"""Directory this process' over-long outputs are kept in, created on demand.

Made once per process rather than per call, and removed at interpreter exit:
the whole point of keeping the output is that a *later* call can read it, so
it has to outlive the call that produced it -- and to end with the CLI that
produced it rather than accumulate in the temp directory forever.
"""

_kept_count = itertools.count(1)
"""Numbers the kept files so two truncated outputs never share a name."""


def _scratch_directory() -> Path:
    """Return the directory kept outputs go in, creating it on first use."""
    global _scratch_dir
    if _scratch_dir is None:
        _scratch_dir = Path(tempfile.mkdtemp(prefix=_SCRATCH_PREFIX))
        atexit.register(shutil.rmtree, _scratch_dir, True)
    return _scratch_dir


def _decoded_chunks(stream: BinaryIO) -> Iterator[str]:
    """Yield the decoded text of ``stream`` in chunks, reading from the start.

    Decoded incrementally, so a multi-byte character split across two reads
    comes back whole, and undecodable bytes are replaced rather than raised
    (see ``_CHILD_ERRORS``).
    """
    stream.seek(0)
    decoder = codecs.getincrementaldecoder(_CHILD_ENCODING)(_CHILD_ERRORS)
    while chunk := stream.read(_READ_CHUNK_BYTES):
        piece = decoder.decode(chunk)
        if piece:
            yield piece
    rest = decoder.decode(b"", final=True)
    if rest:
        yield rest


def _remember_tail(tail: deque[str], tail_len: int, piece: str, budget: int) -> int:
    """Append ``piece`` to ``tail`` and drop what falls before its last ``budget`` characters.

    ``tail`` holds the end of a long stream in as many pieces as it arrived in,
    which is what keeps a gigabyte of output from having to fit in memory;
    only the last ``budget`` characters are ever kept. Returns the new length.
    """
    if budget <= 0:
        return 0
    tail.append(piece)
    tail_len += len(piece)
    while tail and tail_len - len(tail[0]) >= budget:
        tail_len -= len(tail.popleft())
    excess = tail_len - budget
    if excess > 0:
        first = tail.popleft()
        tail.appendleft(first[excess:])
        tail_len -= excess
    return tail_len


def _keep_full_output(stream: BinaryIO, label: str) -> Path:
    """Copy the whole of ``stream`` into a file that outlives the call, return its path."""
    path = _scratch_directory() / f"{label}-{next(_kept_count)}.txt"
    stream.seek(0)
    with path.open("wb") as dst:
        shutil.copyfileobj(stream, dst, _READ_CHUNK_BYTES)
    return path


def _truncation_marker(path: Path, total: int, head: int, tail: int) -> str:
    """Describe what was cut, and how to read it, in the middle of a shortened stream.

    The numbers are spelled out because the model cannot see how long the
    stream was any other way, and the path comes with the expression to read
    the rest -- an instruction it can follow without a lookup in the docs.
    """
    omitted = total - head - tail
    return (
        f"\n... [{omitted:,} of {total:,} characters omitted here: showing the first "
        f"{head:,} and the last {tail:,}.\n"
        f"     The whole output is in {path} -- read more with "
        f"open({str(path)!r}, encoding='utf-8', errors='replace').read()[{head}:] "
        f"or search the file for what you need.] ...\n"
    )


def _read_back(stream: BinaryIO, max_chars: int, label: str) -> _CappedStream:
    """Return the child's output, capped at ``max_chars`` characters per stream.

    Called once the child has exited (see ``_collect``), so the end of the file
    is the end of what the code printed.

    A stream that fits in ``max_chars`` is returned whole, exactly as written.
    A longer one comes back as its beginning and its end around a marker
    that says how much was omitted and where the whole of it was kept -- see
    :func:`_keep_full_output`. The marker is a few hundred characters on top of
    the cap; what it says is worth more than the characters it costs. The head
    is what the code printed first (what it was working on); the tail is what it
    ended with, which is where the error is when the code failed. Nothing is
    lost: the model can read the rest from the file in a later call, so the cap
    costs one extra call when it matters and nothing when it does not.

    ``max_chars <= 0`` means no cap at all -- the one setting for a user who
    wants the output to reach the model however long it is.

    Args:
        stream: The file the child wrote this stream to.
        max_chars: The most characters to return for this stream (0 = no cap).
        label: ``"stdout"`` or ``"stderr"``, used to name the kept file.
    """
    if max_chars <= 0:
        text = "".join(_decoded_chunks(stream))
        return _CappedStream(text=text, total_chars=len(text))

    # stdout keeps more of its head (what the code was working on); stderr
    # keeps more of its tail, where a traceback's reason is (3:2 versus 1:4).
    head_budget = max_chars * 3 // 5 if label == "stdout" else max_chars // 5
    tail_budget = max_chars - head_budget
    head_parts: list[str] = []
    head_len = 0
    tail: deque[str] = deque()
    tail_len = 0
    total = 0
    truncated = False

    for piece in _decoded_chunks(stream):
        total += len(piece)
        if truncated:
            tail_len = _remember_tail(tail, tail_len, piece, tail_budget)
            continue
        head_parts.append(piece)
        head_len += len(piece)
        if head_len <= max_chars:
            continue
        # Over the cap: this is the last time the whole text is in one piece.
        truncated = True
        joined = "".join(head_parts)
        head_parts = [joined[:head_budget]]
        head_len = head_budget
        tail_len = _remember_tail(tail, tail_len, joined[head_budget:], tail_budget)

    if not truncated:
        text = "".join(head_parts)
        return _CappedStream(text=text, total_chars=total)

    head_text = "".join(head_parts)
    tail_text = "".join(tail)
    path = _keep_full_output(stream, label)
    marker = _truncation_marker(path, total, len(head_text), len(tail_text))
    return _CappedStream(
        text=head_text + marker + tail_text,
        total_chars=total,
        path=path,
    )


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Kill the child process and every process it spawned.

    ``proc`` was started with ``start_new_session=True``, so its pid is also the
    id of its own process group: one ``killpg`` takes down the child and all of
    its descendants. The direct child is signalled as well, in case it left the
    group (for example by calling ``setsid()`` itself). Failures are ignored --
    the process may already be gone.
    """
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = proc.pid
    for target, kill in ((pgid, os.killpg), (proc.pid, os.kill)):
        with contextlib.suppress(OSError):
            kill(target, signal.SIGKILL)


def _max_output_chars() -> int:
    """Return how many characters of each stream may come back with a result.

    ``LLM_CLI_TOOL_OUTPUT_CHARS`` overrides :data:`DEFAULT_MAX_OUTPUT_CHARS`;
    ``0`` (or a negative number) turns the cap off. A value that is not a whole
    number is ignored in favour of the default -- a typo must not be what makes
    the cap disappear or refuse every call.
    """
    raw = os.environ.get(ENV_MAX_OUTPUT_CHARS, "").strip()
    if not raw:
        return DEFAULT_MAX_OUTPUT_CHARS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_OUTPUT_CHARS
    return max(0, value)


def execute_python(code: str, explanation: str = "") -> ExecResult | ToolError:
    """Execute Python code in a subprocess and return the result.

    The child is started in its own session (``start_new_session=True``), so a
    Ctrl+C in the terminal is *not* delivered to the code being run -- it would
    otherwise never stop on its own. On ``KeyboardInterrupt`` the child's whole
    process group is killed first (the code plus everything it spawned) and the
    interrupt is then re-raised, so the prompt comes back with nothing left
    running in the background.

    The child is given no descriptor on the terminal (see ``_CHILD_STDIN``): its
    stdin is ``/dev/null``, and its stdout and stderr are files read back once it
    exits (see ``_collect``). Tool code therefore cannot read what the user types
    at the prompt, cannot consume the Ctrl+C meant for the CLI, and cannot leave
    the terminal in raw mode -- where ``ISIG`` off means Ctrl+C stops being a
    signal at all, and the CLI (and the shell after it) ignores the key entirely.
    As a second line of defence the terminal's settings are captured before the
    run and put back after it, however the run ends (see
    ``llm_cli_py.utils.terminal``).

    The run has no time limit: the call returns when the code does, however long
    that takes. Ctrl+C is what ends a run early, and it takes down the whole
    process group before the interrupt goes on to the caller. A tool call
    therefore blocks the turn for as long as the code runs, which is why work
    that is not needed right away is better started detached -- and because the
    output is a file rather than a pipe, a process the code detaches does not
    hold the call open waiting for the pipe to close.

    The *output* is capped, unlike the run: at most
    :data:`DEFAULT_MAX_OUTPUT_CHARS` characters of each stream (or
    ``LLM_CLI_TOOL_OUTPUT_CHARS``, 0 for no cap) come back in the result. A run
    that takes long is watched and can be interrupted, but a tool result that is
    too long for the model's context fails at the API -- and the result is
    already part of the conversation, so the same oversized message is refused
    on every later request of the session too. What does not fit is kept whole
    in a file the result names (see :func:`_read_back`), so the cap costs one
    extra call to read the rest and loses nothing.

    Code that calls ``subprocess`` with ``shell=True`` and an argv list is
    refused before anything runs (see ``_check_shell_true_with_list``), because
    the shell would ignore everything after the first element.

    Args:
        code: The Python code to run.
        explanation: Why this code is being run, written for the user: one
            short sentence. Required, in the schema and here, because the reason
            is part of the call rather than optional commentary: the display
            prints it in the transcript directly after the code, so a reader sees
            why the script ran and not only that it did. It is empty by default
            only so that a call arriving without one is refused with a sentence
            the model can act on, instead of a ``TypeError`` about a signature it
            cannot see.

            What this function does with it is nothing: the display prints it
            from the call's own arguments. It is validated here anyway, so the
            requirement holds whichever layer a call comes through.

    Returns:
        ExecResult on completion, ToolError on failure.

    Raises:
        KeyboardInterrupt: If the user interrupts the execution (Ctrl+C).
    """
    # A call without a reason is refused before anything runs, with the fix
    # spelled out -- the same treatment as a shell=True argv list below. The
    # refusal is a tool result, so the turn survives: the model reads what was
    # missing, sends the call again with it, and nothing has to be typed twice.
    if not explanation.strip():
        return ToolError(
            error=(
                "execute_python was NOT run: 'explanation' is missing or empty.\n"
                "  It is required: one short sentence, written for the user, saying "
                "why this code needs to run --\n"
                "  it is shown in the transcript right after the code. Send the call "
                "again with it, e.g.\n"
                '  {"code": "...", "explanation": "Check which Python version is installed."}'
            )
        )

    # Refuse subprocess calls whose argv list would be ignored by the shell,
    # rather than running code that does not do what it looks like it does.
    refusal = _check_shell_true_with_list(code)
    if refusal:
        return ToolError(error=refusal)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(code)

    proc: subprocess.Popen[bytes] | None = None
    try:
        # Whatever the child does to the terminal -- see ``_CHILD_STDIN`` for why
        # it should be able to do nothing at all -- the settings the user had are
        # the ones in force once the run is over, so a stray raw mode cannot
        # outlive the tool that set it.
        #
        # The output goes to files rather than pipes (see ``_collect``): code is
        # allowed to leave a process running behind it, and a descendant holding
        # the write end of a pipe would hold this call open for as long as it
        # ran -- a `Popen(..., start_new_session=True)` that returned at once
        # still waited out the child it had detached.
        with terminal.preserved(), _collect() as (out_file, err_file):
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            proc = subprocess.Popen(
                [_resolve_child_python(), str(tmp_path)],
                # The child gets no descriptor on the terminal: it cannot read
                # the user's keystrokes, and it cannot leave the terminal in a
                # state the next prompt would take for its own (see
                # ``_CHILD_STDIN``).
                stdin=_CHILD_STDIN,
                stdout=out_file,
                stderr=err_file,
                env=env,
                # Own session = own process group. The terminal's Ctrl+C
                # therefore skips the executed code, which is killed explicitly
                # below instead; Ctrl+Z at the prompt, which stops the CLI, does
                # not reach the code either -- the code keeps running while the
                # CLI is suspended.
                start_new_session=True,
            )
            proc.wait()
            max_chars = _max_output_chars()
            stdout = _read_back(out_file, max_chars, "stdout")
            stderr = _read_back(err_file, max_chars, "stderr")
        return ExecResult(
            stdout=stdout.text,
            stderr=stderr.text,
            exit_code=proc.returncode,
            stdout_file=str(stdout.path) if stdout.path is not None else None,
            stderr_file=str(stderr.path) if stderr.path is not None else None,
        )
    except KeyboardInterrupt:
        # Kill the child and everything it spawned, then let the interrupt
        # continue to the caller (the session loop silently returns to the
        # prompt). Waiting for the child here only waits for a process that has
        # just been SIGKILLed, so it cannot hold the prompt back.
        if proc is not None and proc.poll() is None:
            _kill_process_group(proc)
            with contextlib.suppress(Exception):
                proc.wait()
        raise
    except Exception as e:
        if proc is not None and proc.poll() is None:
            _kill_process_group(proc)
        return ExecResult(
            stdout="",
            stderr=str(e),
            exit_code=-1,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# Tool schema definition
PYTHON_TOOL_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "description": "The Python code to run. Use `print()` to produce output.",
        },
        # Second, and required: a call has to say why it is being made, and the
        # display prints that sentence after the code it explains.
        "explanation": {
            "type": "string",
            "description": (
                "Why this code needs to run, in one short sentence addressed to the user. "
                "It is shown in the transcript right after the code, so state the reason "
                "for the call, not a restatement of what the code does."
            ),
        },
    },
    "required": ["code", "explanation"],
}

PYTHON_TOOL_DESCRIPTION = f"""\
Run Python code in a subprocess and return its stdout and stderr.

This call blocks until the code exits. There is no timeout, and none is needed:
a run that hangs is ended by the user with Ctrl+C, which kills the child and
everything it spawned. So let the call wait -- do not write a time.sleep(...)
loop that re-checks the work, and do not pass timeout= to subprocess. Both are
guesses at a duration, and a wrong guess costs a round trip to discover; the
call simply returns when the code does.

Because the call waits, keep each run short and print what you need as you go.
Work whose result you do not need yet is better started detached, with its own
output file:

  log = open("/tmp/build.log", "wb")
  subprocess.Popen([...], stdout=log, stderr=subprocess.STDOUT,
                   start_new_session=True)

The call returns with the code that started it; what the detached process does
next is not this call's to wait for. Give it a file of its own -- output it
inherits is read until this call returns and not kept after that. Check on it in
a later call by reading the file.

There is no time limit, but there is an output limit: at most
{DEFAULT_MAX_OUTPUT_CHARS:,} characters of stdout and {DEFAULT_MAX_OUTPUT_CHARS:,} of stderr
come back with the result. Longer output is cut to its beginning and its end,
with a marker saying how much was omitted and the path of a file holding all of
it -- read the rest from that file in a later call (open(path).read()[N:]), or
print only what you need (a count, a head, a grep) instead of the whole thing.
So a big print() does not end the session: the result is part of the
conversation, and one too long for the context would be sent again on every
later request.

Every call also carries an "explanation": one sentence, written for the user,
saying why this code needs to run. It is required, and it is shown in the
transcript right after the code -- so write the reason for the call rather than
a description of the code.
"""
