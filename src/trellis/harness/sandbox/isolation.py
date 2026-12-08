"""One isolation layer for commands that share a machine: the tenant's shared sandbox (a
container of the tenant's, :mod:`trellis.harness.sandbox.shared`) and the host itself, when an
administrator allows commands there (:class:`HostSandbox`, :func:`isolated_run`). Both run every
command through :class:`Isolation`, the same scripts, so the same boundaries hold in both:

* **a tenant's own** — a base directory and a range of uids per tenant (``<root>/t-<digest>``,
  :data:`TENANT_UIDS` uids from :data:`UID_BASE`); a tenant's runs never get another's;
* **a run's own** — a workspace (``<root>/t-<digest>/<run's name>``, mode 0700) and an
  unprivileged uid of its own, made when the run first needs them; its commands cannot read,
  list or write another run's workspace (its owner and mode), see another run's processes (each
  command runs in a process namespace of its own, with a ``/proc`` of its own) or signal them
  (another uid), nor read the service's files: the layer's registry (``<root>/.trellis``) is
  root's alone, the paths in ``hidden`` (the service's working folder and home, by default on
  the host) are covered, and every filesystem but the workspace is read-only to it;
* **limits** per command (:class:`Limits`): CPU time, memory (address space), processes (per
  uid: per run), the largest file and the open files, and the call's wall-clock timeout —
  a runaway command is stopped, said in its result (``ExecResult.limit``), and the others go on;
  and per run, the disk its workspace takes (``Limits.workspace_mib``), measured after each of
  the model's commands: past it, the command fails (``limit: "disk"``) until files are
  deleted;
* **no secret** — a command gets an environment of its own (:data:`PATH`, its ``HOME`` and
  ``TMPDIR`` in its workspace, ``LANG``, and what its caller passes), never the service's;
  the network is off (a network namespace of its own) unless the administrator opens it;
* **clean-up** — a command's processes end with it (its process namespace goes); a run's end
  (:meth:`Isolation.release`) kills whatever of its uid is left, deletes its workspace and frees
  its uid; the reaper (``sandbox.reap``) does so for runs that ended without it, and, on the
  host, for a workspace whose run no store knows once the process that made it is proven dead
  (:data:`ORPHANS`: the lock that process held for its life is free);
* **audit** — every command is logged (:data:`AUDIT`) and, in a run, on its stream (the
  ``sandbox_command`` event): who, tenant, run, the command, its exit code, its duration and the
  limit it hit.

What it needs of the machine (or the container): Linux, util-linux's ``unshare``, ``setpriv``
and ``prlimit``, and root — the service itself, or a helper that runs a command as root
(``HostSandbox(helper=("sudo", "-n"))``). Without them it refuses (:meth:`HostSandbox.
cannot_isolate`), never running a command as the service's own user."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import posixpath
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from trellis.contracts import ConfigurationError, ToolError, stable_id
from trellis.harness.runtime import current
from trellis.harness.sandbox.base import (
    OUTPUTS,
    OUTPUTS_PATH,
    RUN,
    SKILLS,
    SKILLS_PATH,
    TENANT,
    ExecResult,
    SandboxLost,
    SandboxRef,
    SandboxSpec,
)
from trellis.harness.sandbox.docker import OUTPUT_BYTES, _Tail
from trellis.harness.tools.base import REMOTE_TIMEOUT_SECONDS

log = logging.getLogger("trellis.sandbox")

#: The logger every command is recorded on, one JSON object a line.
AUDIT: Final = "trellis.sandbox.audit"
#: The ``CUSTOM`` event a run's command is recorded with on its stream.
COMMAND_EVENT: Final = "sandbox_command"
#: What the layer launches a command with (util-linux).
TOOLS: Final = ("unshare", "setpriv", "prlimit")
#: The first uid a run gets, the uids each tenant has, and the most tenants one root holds.
UID_BASE: Final = 1_000_000_000
TENANT_UIDS: Final = 1_000
TENANTS: Final = 1_000_000
#: The layer's own folder under its root: root's alone (the runs' uids, labels, pid files).
REGISTRY: Final = ".trellis"
#: The folder under the root of the files the host's service processes each hold locked for
#: their life (``<uid>/<id>``, a folder each service uid's own): a workspace names its
#: maker's, so a reaper can prove that process dead (:data:`ORPHANS`).
MAKERS: Final = ".makers"
#: What a workspace's maker is called: the service's uid and an id of the process's own.
MAKER: Final = re.compile(r"[0-9]+/[0-9a-f]{32}")
#: How long measuring a workspace's disk (:meth:`Isolation.used`) may take.
DU_SECONDS: Final = 30
MIB: Final = 1024 * 1024
#: Where the host's workspaces are, unless another root is given.
HOST_ROOT: Final = "/var/lib/trellis/workspaces"
#: The labels a host workspace adds: whose run it is, and the layer that keeps it (a digest).
USER: Final = "trellis.user"
LAYER: Final = "trellis.layer"
#: A command's ``PATH``, and the environment the layer's own root commands get.
PATH: Final = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
ROOT_ENV: Final = {"PATH": PATH, "LANG": "C.UTF-8"}
#: The largest file a read returns (a larger one is read in parts with a command).
READ_MAX_BYTES: Final = 64 * 1024 * 1024
#: Kept results are read at this path (``tools.results``): the run's own, in its workspace.
RESULTS_PATH: Final = "/large_tool_results"
#: The longest command an audit record keeps.
AUDIT_CHARS: Final = 8_192
#: A path the layer passes to its scripts: absolute, nothing a shell would split.
SAFE_PATH: Final = re.compile(r"/[A-Za-z0-9_./-]*")
NAME: Final = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
VARIABLE: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: What each limit a command hit is called (``ExecResult.limit``), by its exit (128 + the
#: signal) or by what it printed.
EXIT_LIMITS: Final = {152: "cpu", 153: "file"}  # SIGXCPU, SIGXFSZ
PRINTED_LIMITS: Final = (
    ("File too large", "file"),
    ("Too many open files", "files"),
    ("Cannot fork", "processes"),
    ("can't fork", "processes"),
    ("Resource temporarily unavailable", "processes"),
    ("MemoryError", "memory"),
    ("Cannot allocate memory", "memory"),
    ("bad_alloc", "memory"),
    ("out of memory", "memory"),
)

# ----------------------------------------------------------------------------- the scripts
#: Makes the root ``$1`` where it is not there, and each folder above it that is not there
#: either, every folder it makes 0711: a service that is not root opens its maker's file under
#: the root (:data:`MAKERS_FOLDER`) by the path, as its own uid. Made by ``mkdir -p`` under the
#: scripts' ``umask 077``, a folder above the root was root's alone (0700) and no maker was held.
#: A folder that was there keeps its mode.
_ROOT = (
    'mkroot() { [ -d "$1" ] || { mkroot "$(dirname -- "$1")" '
    '&& { mkdir -- "$1" 2>/dev/null && chmod 711 -- "$1"; [ -d "$1" ]; }; }; }\n'
)
#: The trial a layer runs once before it says it can isolate here (``R w uid`` then a staged
#: command: :meth:`Isolation.staged`): a throwaway workspace ``w`` made under the root ``R``
#: as the first command's is, the command run in it as every command runs, and ``w`` removed.
TRIAL: Final = (
    _ROOT
    + r"""R=$1 w=$2 u=$3; shift 3
umask 077
mkroot "$R" && chmod 711 "$R" && rm -rf "$w" && mkdir -p "$w/.tmp" \
  && chown -R "$u:$u" "$w" && chmod 700 "$w" "$w/.tmp" \
  || { rm -rf "$w"; echo "no workspace can be made under $R" >&2; exit 70; }
"$@"; s=$?
rm -rf "$w"
exit $s
"""
)
#: What the trial runs as the run's uid: exit 0 only as uid ``$1`` (read from ``/proc``, with
#: no tool of the machine's).
TRIAL_COMMAND: Final = (
    'while read -r k r _; do [ "$k" = Uid: ] && [ "$r" = "$1" ] && exit 0; '
    'done < /proc/self/status; echo "the command did not run as uid $1" >&2; exit 1'
)
#: The most the trial may take, in seconds.
TRIAL_SECONDS: Final = 30
#: Kills every process of the uid it runs as but itself, until none is left (as that uid: a
#: signal reaches its own processes only).
_KILL_OWN = (
    "i=0; while :; do found=; for p in /proc/[0-9]*; do "
    '[ "${p#/proc/}" = "$$" ] && continue; [ -O "$p" ] && found=1 && break; done; '
    '[ -z "$found" ] && exit 0; kill -9 -1 2>/dev/null; i=$((i + 1)); '
    '[ "$i" -lt 100 ] || exit 1; sleep 0.05; done'
)
_KILLALL = (
    'killall() { setpriv --reuid="$1" --regid="$1" --clear-groups sh -c \''
    + _KILL_OWN
    + '\' || { echo "the processes of uid $1 do not end" >&2; return 1; }; }\n'
)
#: Claims a folder of the registry: made, and a file in it made only if it is not there (the
#: shell's own ``set -C``, an exclusive open). ``mkdir`` alone is not a claim: uutils' (Ubuntu
#: 26.04's) checks that the folder is not there, then takes the EEXIST of a call that made it
#: first for success, so two calls at once both had it (one uid for two runs).
_CLAIM = 'claim() { mkdir "$1" 2>/dev/null && (set -C; : > "$1/.claim") 2>/dev/null; }\n'
#: The workspace ``$n`` found made: ``uid home old`` printed, and ``$maker`` (when there is
#: one) its maker from now on — under the workspace's lock (its ``.claim``), which the reaper
#: takes before it proves a maker dead (:data:`ORPHANS`); fails when it is not there (or no
#: longer). Without ``flock`` it is found all the same, unlocked, as before there was a lock.
_OLD = r"""old() {
  d=$reg/ws/$n
  [ -s "$d/uid" ] || return 1
  { flock -x 8 2>/dev/null
    [ -s "$d/uid" ] || return 1
    [ -z "$maker" ] || printf '%s' "$maker" > "$d/maker"
    echo "$(cat "$d/uid") $(cat "$d/home") old"; } 8<>"$d/.claim"
}
"""
#: Makes (or finds) a run's workspace: ``R tenant name labels base per most maker`` → ``uid
#: home new|old``. The tenant's uid range is taken the first time (a block of its own), the
#: run's uid is the first free one in it, the workspace is made empty, the run's uid's; its
#: maker (``maker``: the process's that asked, ``""`` for none) recorded.
OPEN: Final = (
    _ROOT
    + _KILLALL
    + _CLAIM
    + _OLD
    + r"""set -u
R=$1 t=$2 n=$3 labels=$4 base=$5 per=$6 most=$7 maker=$8
reg=$R/.trellis
umask 077
mkroot "$R" \
  && mkdir -p "$reg/ws" "$reg/uids" "$reg/blocks" "$reg/tenants" "$reg/stage" "$reg/pids" \
  && chmod 711 "$R" && chmod 700 "$reg" \
  || { echo "the workspace was not made: no registry under $R" >&2; exit 70; }
old && exit 0
if claim "$reg/tenants/$t"; then
  b=0
  while [ "$b" -lt "$most" ] && ! claim "$reg/blocks/$b"; do b=$((b + 1)); done
  if [ "$b" -ge "$most" ]; then
    rm -rf "$reg/tenants/$t"; echo "no uid range is left for a tenant ($most tenants)" >&2; exit 75
  fi
  echo "$b" > "$reg/tenants/$t/.block" && mv "$reg/tenants/$t/.block" "$reg/tenants/$t/block"
fi
i=0
while [ ! -s "$reg/tenants/$t/block" ]; do
  i=$((i + 1)); [ "$i" -lt 100 ] || exit 70; sleep 0.05
done
if ! claim "$reg/ws/$n"; then  # another call is making it: its workspace
  i=0
  while [ ! -s "$reg/ws/$n/uid" ] && [ "$i" -lt 200 ]; do i=$((i + 1)); sleep 0.05; done
  old && exit 0  # else what a call that died left: made again
fi
b=$(cat "$reg/tenants/$t/block"); lo=$((base + b * per)); hi=$((lo + per)); u=$lo
while [ "$u" -lt "$hi" ] && ! claim "$reg/uids/$u"; do u=$((u + 1)); done
if [ "$u" -ge "$hi" ]; then
  rm -rf "$reg/ws/$n"; echo "no uid is free for this tenant ($per runs at once)" >&2; exit 75
fi
printf '%s' "$n" > "$reg/uids/$u/ws"; printf '%s' "$labels" > "$reg/ws/$n/labels"
w=$R/$t/$n
killall "$u" \
  && mkdir -p "$R/$t" && chmod 711 "$R/$t" && rm -rf "$w" \
  && mkdir -p "$w/.tmp" "$w/.results" "$w/outputs" \
  && chown -R "$u:$u" "$w" && chmod 700 "$w" "$w/.tmp" "$w/.results" "$w/outputs" \
  || { rm -rf "$reg/ws/$n" "$reg/uids/$u"; echo "the workspace was not made: $w" >&2; exit 70; }
printf '%s' "$w" > "$reg/ws/$n/home"
[ -z "$maker" ] || printf '%s' "$maker" > "$reg/ws/$n/maker"
printf '%s' "$u" > "$reg/ws/$n/uid"
echo "$u $w new"
"""
)
#: A run's workspace, found again by a later attempt (``R name maker`` → ``uid home``; exit 3:
#: none), whatever an earlier attempt's commands left running killed (a crash's), and ``maker``
#: (when there is one) its maker from now on, under its lock (as :data:`_OLD`).
ATTACH: Final = (
    _KILLALL
    + r"""d=$1/.trellis/ws/$2 maker=$3
[ -s "$d/uid" ] || exit 3
{ flock -x 8 2>/dev/null
  [ -s "$d/uid" ] || exit 3
  u=$(cat "$d/uid"); killall "$u" || exit 70
  [ -z "$maker" ] || printf '%s' "$maker" > "$d/maker"
  echo "$u $(cat "$d/home")"; } 8<>"$d/.claim" || exit 3
"""
)
#: A run's end (``R name``): its uid's processes killed, its workspace deleted, its uid freed.
RELEASE: Final = (
    _KILLALL
    + r"""reg=$1/.trellis n=$2
[ -s "$reg/ws/$n/uid" ] || { rm -rf "$reg/ws/$n"; exit 0; }
u=$(cat "$reg/ws/$n/uid")
killall "$u" || exit 70
rm -rf "$(cat "$reg/ws/$n/home")" || exit 70
rm -rf "$reg/uids/$u" "$reg/ws/$n"
"""
)
#: Every workspace under the root: its name and labels, a tab between, one a line.
LIST: Final = r"""reg=$1/.trellis
[ -d "$reg/ws" ] || exit 0
for d in "$reg"/ws/*/; do
  [ -s "${d}uid" ] || continue
  n=${d%/}; printf '%s\t%s\n' "${n##*/}" "$(cat "${d}labels")"
done
"""
#: The folder of a service uid's maker files (``R uid``): ``<root>/.makers/<uid>``, that uid's
#: own (0700), under the root's (0711).
MAKERS_FOLDER: Final = (
    _ROOT
    + r"""R=$1 u=$2
umask 077
mkroot "$R" && mkdir -p "$R/.makers/$u" && chmod 711 "$R" "$R/.makers" \
  && chown "$u" "$R/.makers/$u" && chmod 700 "$R/.makers/$u"
"""
)
#: The workspaces named (``R name...``) whose maker is proven dead, released as :data:`RELEASE`
#: does (what their uid still runs killed: a service killed leaves its commands running), each
#: printed. Proven: the maker's file is there (``<root>/.makers/<uid>/<id>``) and its lock is
#: free — the kernel's, which goes with the process that held it however it ended. A workspace
#: that names no maker, whose maker's file is gone, or whose lock cannot be tried (no
#: ``flock``, an error) is left alone: nothing proves its maker dead. Then the files of dead
#: makers that no workspace names are removed.
ORPHANS: Final = (
    _KILLALL
    + r"""R=$1; shift
reg=$R/.trellis
for n in "$@"; do
  d=$reg/ws/$n
  [ -s "$d/uid" ] && [ -s "$d/maker" ] || continue
  { flock -xn 8 2>/dev/null || continue
    [ -s "$d/uid" ] || continue
    m=$(cat "$d/maker")
    case $m in [0-9]*/[0-9a-f]*) ;; *) continue ;; esac
    case $m in */*/* | *[!0-9a-f/]*) continue ;; esac
    { flock -xn 9; } 9<"$R/.makers/$m" 2>/dev/null || continue
    u=$(cat "$d/uid")
    killall "$u" && rm -rf "$(cat "$d/home")" || continue
    rm -rf "$reg/uids/$u" "$d"
    printf '%s\n' "$n"
  } 8<"$d/.claim"
done
named=" "
for x in "$reg"/ws/*/maker; do [ -f "$x" ] && named="$named$(cat "$x") "; done
for f in "$R"/.makers/*/*; do
  [ -f "$f" ] || continue
  m=${f#"$R/.makers/"}
  case $named in *" $m "*) continue ;; esac
  { flock -xn 9 && rm -f "$f"; } 9<"$f" 2>/dev/null
done
exit 0
"""
)
#: Runs ``$@`` (the launcher) in the background so its process id is known, written to the pid
#: file ``$0`` (root's: a run cannot change it), which :data:`KILL_PID` kills by; its input the
#: wrapper's (by way of fd 3: a job in the background reads /dev/null otherwise).
PIDWRAP: Final = 'exec 3<&0; "$@" <&3 3<&- & echo $! > "$0"; wait $!; s=$?; rm -f "$0"; exit $s'
KILL_PID: Final = (
    'for i in 1 2 3 4 5 6 7 8 9 10; do [ -s "$0" ] && break; sleep 0.1; done; '
    '[ -s "$0" ] && kill -KILL "$(cat "$0")" 2>/dev/null; rm -f "$0"; true'
)
#: Inside the command's own namespaces, as root: the service's paths hidden, the workspace (and
#: its temporary folder, as /tmp, /var/tmp and /dev/shm) the only writable places — each other
#: filesystem read-only — the run's aliases bound (each a folder of its workspace, made the
#: run's when it has none: a workspace made before the alias was; one marked ``?`` only while
#: its folder is there, never made), the limits set, then the command run as the run's uid
#: with no capability and an environment of its own (``env -i``).
STAGE: Final = r"""w=$1 u=$2 hide=$3 alias=$4 cpu=$5 cpuhard=$6 mem=$7 nproc=$8 fsize=$9; shift 9
nofile=$1 cwd=$2; shift 2
fail() { echo "the command was not started: $1" >&2; exit 126; }
for p in $hide; do
  [ -e "$p" ] || continue
  mount -t tmpfs -o size=4k,mode=000 trellis-hidden "$p" || fail "$p is not hidden"
done
mount --bind "$w" "$w" || fail "its workspace cannot be mounted"
keep=" $w "
for d in /tmp /var/tmp /dev/shm; do
  [ -d "$d" ] || continue
  case "$w/" in "$d"/*) continue ;; esac
  mount --bind "$w/.tmp" "$d" || fail "$d cannot be its own"
  keep="$keep$d "
done
for a in $alias; do
  case $a in "?"*) a=${a#?}; [ -d "${a%%=*}" ] || continue ;; esac
  src=${a%%=*} dst=${a#*=}
  [ -d "$src" ] || { mkdir -p "$src" && chown "$u:$u" "$src" && chmod 700 "$src"; } \
    || fail "$dst has no folder"
  { mkdir -p "$dst" && mount --bind "$src" "$dst"; } || fail "$dst cannot be its own"
  keep="$keep$dst "
done
mounts=$(while read -r _ m _; do printf '%s\n' "$m"; done < /proc/self/mounts)
for m in $mounts; do
  case "$keep" in *" $m "*) continue ;; esac
  case "$m" in /proc|/proc/*|/sys|/sys/*|/dev|/dev/*) continue ;; esac
  mount -o remount,bind,ro "$m" 2>/dev/null || [ "$m" != / ] || fail "the filesystem stays writable"
done
echo 1000 > /proc/self/oom_score_adj 2>/dev/null
cd "$cwd" || fail "no folder $cwd"
prlimit --cpu="$cpu:$cpuhard" --as="$mem" --nproc="$nproc" --fsize="$fsize" --nofile="$nofile" \
  --core=0 -- setpriv --reuid="$u" --regid="$u" --clear-groups --inh-caps=-all \
  --bounding-set=-all --no-new-privs -- env -i "$@"
"""
#: A file of the run's, as the run's uid (``path max``): exit 3, no such file; 4, not a file;
#: 5, past ``max`` bytes.
READ: Final = (
    '[ -e "$1" ] || exit 3; [ -f "$1" ] || exit 4; '
    's=$(wc -c < "$1") || exit 6; [ "$s" -le "$2" ] || exit 5; exec cat -- "$1"'
)
#: A file written, as the run's uid, from the standard input (its folders made).
WRITE: Final = 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"'


class Limits(BaseModel):
    """What one command may use: ``cpu_seconds`` of CPU time (each process), ``memory_mib`` of
    address space (each process), ``processes`` at once (the run's uid's, every command of the
    run together), a file of at most ``file_mib``, ``open_files`` at once; its wall-clock time
    is the call's timeout. And what a run's workspace may keep: ``workspace_mib`` of disk,
    every file of the run's together, measured after each of the model's commands (the
    workspace's own limits', never a call's): past it, the command fails (``limit: "disk"``),
    and so does each later one until files are deleted — a command is never refused before it
    runs, so one that deletes them goes on. One command can go past it while it runs: the
    workspaces' own volume, of a size of its own, keeps the service's disk
    (``docs/sandbox.md``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cpu_seconds: int = Field(default=120, gt=0)
    memory_mib: int = Field(default=2_048, gt=0)
    processes: int = Field(default=256, gt=0)
    file_mib: int = Field(default=1_024, gt=0)
    open_files: int = Field(default=1_024, gt=0)
    workspace_mib: int = Field(default=2_048, gt=0)


@dataclass(frozen=True, slots=True)
class Ran:
    """What a root command did: its exit (128 + the signal that killed it) and its output."""

    code: int
    out: _Tail
    err: _Tail


class Runner(Protocol):
    """Runs a command as root where the workspaces are (this machine, a container)."""

    async def run(
        self, argv: Sequence[str], *, stdin: bytes | None = None, keep: int | None = OUTPUT_BYTES
    ) -> Ran:
        """Run ``argv`` as root, ``stdin`` its input (else none), each stream's last ``keep``
        bytes kept (``None``: all)."""
        ...


class HostRunner:
    """Root commands on this machine: the service's own when it is root, else through
    ``helper`` (a command that runs another as root: ``("sudo", "-n")``); never with the
    service's environment (:data:`ROOT_ENV`)."""

    def __init__(self, helper: Sequence[str] = ()) -> None:
        self.helper = tuple(helper)

    async def run(
        self, argv: Sequence[str], *, stdin: bytes | None = None, keep: int | None = OUTPUT_BYTES
    ) -> Ran:
        proc = await asyncio.create_subprocess_exec(
            *self.helper,
            *argv,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=ROOT_ENV,
            start_new_session=True,
        )
        out, err = _Tail(keep), _Tail(keep)
        assert proc.stdout is not None and proc.stderr is not None
        try:
            await asyncio.gather(
                _drain(proc.stdout, out), _drain(proc.stderr, err), _feed(proc.stdin, stdin)
            )
            code = await proc.wait()
        except BaseException:  # its command is killed by its pid file (Isolation.launch)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                proc.kill()
            raise
        return Ran(128 - code if code < 0 else code, out, err)


async def _drain(stream: asyncio.StreamReader, into: _Tail) -> None:
    while chunk := await stream.read(65_536):
        into.add(chunk)


async def _feed(stream: asyncio.StreamWriter | None, data: bytes | None) -> None:
    if stream is None or data is None:
        return
    stream.write(data)
    await stream.drain()
    stream.close()


class Isolation:
    """The layer: workspaces under ``root`` made, found, listed and removed, and commands run
    in them (:meth:`launch`), every one as root through ``runner`` (this machine's, a
    container's). ``network``: ``"none"`` (each command in a network namespace of its own) or
    ``"open"`` (the machine's or the container's own); ``hidden``: paths a command finds empty."""

    def __init__(
        self,
        runner: Runner,
        root: str,
        *,
        network: Literal["none", "open"] = "none",
        hidden: Sequence[str] = (),
        uid_base: int = UID_BASE,
        tenant_uids: int = TENANT_UIDS,
        tenants: int = TENANTS,
    ) -> None:
        self.runner = runner
        self.root = _safe(root, "the workspaces' root")
        if self.root == "/":
            raise ConfigurationError("the workspaces' root is a folder of their own, not /")
        for path in hidden:
            if _within(self.root, _safe(path, "a hidden path")):
                raise ConfigurationError(f"the hidden path {path} hides the workspaces ({root})")
        self.hidden = tuple(hidden)
        self.network: Literal["none", "open"] = network
        self.uid_base, self.tenant_uids, self.tenants = uid_base, tenant_uids, tenants

    @property
    def registry(self) -> str:
        return f"{self.root}/{REGISTRY}"

    async def open(
        self, tenant: str, name: str, labels: Mapping[str, str], *, maker: str = ""
    ) -> tuple[int, str, bool]:
        """The workspace ``name`` of ``tenant``'s, made unless it is: its uid, its folder, and
        whether it was made now; ``maker`` (:data:`MAKER`, ``""`` for none) its maker from now
        on."""
        ran = await self._root(
            OPEN,
            self.root,
            tenant_key(tenant),
            _name(name),
            json.dumps(dict(labels), sort_keys=True),
            str(self.uid_base),
            str(self.tenant_uids),
            str(self.tenants),
            _maker(maker),
        )
        uid, home, made = ran.out.text().split()
        return int(uid), home, made == "new"

    async def attach(self, name: str, *, maker: str = "") -> tuple[int, str]:
        """The workspace ``name`` again (a later attempt's), with what an earlier attempt left
        running killed, ``maker`` its maker from now on; :class:`SandboxLost` when it is
        gone."""
        ran = await self._root(ATTACH, self.root, _name(name), _maker(maker), missing=3)
        if ran.code == 3:
            raise SandboxLost(f"the sandbox {name} is gone", source="tools")
        uid, home = ran.out.text().split()
        return int(uid), home

    async def release(self, name: str) -> None:
        """The run ended: its uid's processes killed, its workspace deleted, its uid freed."""
        await self._root(RELEASE, self.root, _name(name))

    async def listed(self) -> list[tuple[str, dict[str, str]]]:
        """Every workspace under the root, with its labels."""
        ran = await self._root(LIST, self.root)
        found = [line.partition("\t") for line in ran.out.text().splitlines() if line]
        return [(name, json.loads(labels)) for name, _, labels in found]

    async def orphans(self, names: Sequence[str]) -> list[str]:
        """Of the workspaces ``names``, those whose maker is proven dead, released
        (:data:`ORPHANS`)."""
        ran = await self._root(ORPHANS, self.root, *(_name(n) for n in names))
        return ran.out.text().split()

    async def makers(self, uid: int) -> str:
        """The folder of the maker files of the service uid ``uid``, made its own."""
        await self._root(MAKERS_FOLDER, self.root, str(uid))
        return f"{self.root}/{MAKERS}/{uid}"

    async def used(self, home: str) -> int | None:
        """The bytes of disk the workspace ``home`` takes (``du``), else ``None`` — not
        measured within :data:`DU_SECONDS`, or ``du`` failed (a file gone as it counted),
        said in the log: never taken for a workspace past its budget."""
        try:
            async with asyncio.timeout(DU_SECONDS):
                ran = await self.runner.run(["du", "-skx", "--", home])
        except TimeoutError:
            log.warning("the workspace %s was not measured within %s s", home, DU_SECONDS)
            return None
        kib = ran.out.text().split()[:1]
        if ran.code != 0 or not kib or not kib[0].isdigit():
            said = " ".join(ran.err.text().split())[-300:] or f"exit {ran.code}"
            log.warning("the workspace %s was not measured: %s", home, said)
            return None
        return int(kib[0]) * 1024

    async def launch(
        self,
        box: Workspace,
        argv: Sequence[str],
        *,
        limits: Limits,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - the command's, killed past it
        stdin: bytes | None = None,
        keep: int | None = OUTPUT_BYTES,
    ) -> Ran:
        """Run ``argv`` in ``box`` as its uid, in namespaces of its own (processes, mounts, and
        the network unless open), within ``limits``; past ``timeout`` (or cancelled) it is
        killed, with everything it started, and the error raised."""
        given = dict(env or {})
        for name in given:
            if not VARIABLE.fullmatch(name):
                raise ToolError(f"{name!r} is not a variable name", source="tools")
        variables = {
            "PATH": PATH,
            "HOME": box.home,
            "TMPDIR": f"{box.home}/.tmp",
            "LANG": "C.UTF-8",
            "USER": "sandbox",
            **given,
        }
        aliases = " ".join(
            [f"{src}={dst}" for dst, src in box.aliases.items()]
            + [f"?{src}={dst}" for dst, src in box.found.items() if dst not in box.aliases]
        )
        pid_file = f"{self.registry}/pids/{uuid.uuid4().hex}"
        command = [
            *("sh", "-c", PIDWRAP, pid_file),
            *self.staged(
                box.home,
                box.uid,
                argv,
                cwd=box.cwd,
                network=box.network,
                limits=limits,
                variables=variables,
                aliases=aliases,
            ),
        ]
        try:
            async with asyncio.timeout(timeout):
                return await self.runner.run(command, stdin=stdin, keep=keep)
        except BaseException:  # out of time, cancelled, cut off: stopped, not left running
            await asyncio.shield(self.runner.run(["sh", "-c", KILL_PID, pid_file]))
            raise

    def staged(
        self,
        home: str,
        uid: int,
        argv: Sequence[str],
        *,
        cwd: str,
        network: Any,
        limits: Limits,
        variables: Mapping[str, str],
        aliases: str = "",
    ) -> list[str]:
        """How ``argv`` runs as ``uid`` in the workspace ``home`` (from ``cwd``): in namespaces
        of its own (processes, mounts, and the network unless ``network`` is open), staged
        (:data:`STAGE`) within ``limits``, with ``variables`` its whole environment — what a
        command runs as (:meth:`launch`), and the trial (:meth:`HostSandbox.cannot_isolate`)."""
        net = ["--net"] if network == "none" else []
        return [
            *("unshare", "--pid", "--fork", "--mount-proc", "--kill-child", *net, "--"),
            *("sh", "-c", STAGE, "trellis", home, str(uid), " ".join(self.hidden)),
            aliases,
            str(limits.cpu_seconds),
            str(limits.cpu_seconds + 1),
            str(limits.memory_mib * 1024 * 1024),
            str(limits.processes),
            str(limits.file_mib * 1024 * 1024),
            str(limits.open_files),
            cwd,
            *(f"{k}={v}" for k, v in variables.items()),
            *argv,
        ]

    async def _root(self, script: str, *args: str, missing: int | None = None) -> Ran:
        ran = await self.runner.run(["sh", "-c", script, "trellis", *args])
        if ran.code not in (0, missing):
            said = ran.err.text().strip() or f"exit {ran.code}"
            raise ToolError(said, source="tools", retryable=ran.code == 75)
        return ran


class Workspace:
    """A run's workspace, as its tools use it (the ``Sandbox`` protocol): ``uid`` the run's,
    ``home`` its folder. Every command is audited (:data:`AUDIT`, :data:`COMMAND_EVENT`)."""

    def __init__(
        self,
        isolation: Isolation,
        ref: SandboxRef,
        uid: int,
        home: str,
        *,
        limits: Limits,
        network: Literal["none", "open"] = "none",
    ) -> None:
        self.isolation = isolation
        self._ref = ref
        self.uid = uid
        self.home = home
        self.limits = limits
        self.network: Literal["none", "open"] = network
        #: paths a command finds its own folders at (the path → its folder): the run's kept
        #: results at theirs, its outputs folder named from the root (``OUTPUTS_PATH``: where a
        #: model whose framework names every file from the root writes the user's), and what
        #: :meth:`alias` adds
        self.aliases: dict[str, str] = {
            RESULTS_PATH: f"{home}/.results",
            OUTPUTS_PATH: f"{home}/{OUTPUTS}",
        }
        #: paths a command finds a folder of the run's at only while it is there: the skills
        #: the run loaded at theirs (``SKILLS_PATH``), its folder made by the first one written
        #: (:meth:`write`) — a run given no skill has none, its workspace as it was, and every
        #: later attempt's workspace of the run finds those an earlier one wrote
        self.found: dict[str, str] = {SKILLS_PATH: f"{home}/{SKILLS}"}
        #: where a command starts
        self.cwd = home

    @property
    def ref(self) -> SandboxRef:
        return self._ref

    def alias(self, path: str) -> None:
        """Make ``path`` the workspace too, and where commands start: for an agent that names
        its files by the folder it works in elsewhere (Kimi Code's, on this machine)."""
        self.aliases[_safe(path, "an alias")] = self.home
        self.cwd = path

    async def exec(
        self,
        command: str,
        *,
        timeout: float | None = None,  # noqa: ASYNC109 - the command's, killed past it
        env: Mapping[str, str] | None = None,
        limits: Limits | None = None,
    ) -> ExecResult:
        started = time.monotonic()
        try:
            ran = await self.isolation.launch(
                self, ["sh", "-c", command], limits=limits or self.limits, env=env, timeout=timeout
            )
        except BaseException as exc:
            self._audit(command, None, started, "time" if isinstance(exc, TimeoutError) else None)
            raise
        stderr = ran.err.text()
        limit = limit_of(ran.code, stderr)
        self._audit(command, ran.code, started, limit)
        return ExecResult(
            exit_code=ran.code,
            stdout=ran.out.text(),
            stderr=stderr,
            duration_ms=_since(started),
            limit=limit,
        )

    async def over_budget(self) -> str | None:
        """What says the run's workspace takes more disk than its budget
        (``Limits.workspace_mib``: the workspace's own limits, never a call's), else ``None`` —
        also when it could not be measured (:meth:`Isolation.used`). Asked after each of the
        model's commands (``base.within_budget``), not the harness's own."""
        used = await self.isolation.used(self.home)
        budget = self.limits.workspace_mib
        if used is None or used <= budget * MIB:
            return None
        return (
            f"the run's files take {used // MIB} MiB of disk, past the {budget} MiB the run "
            "may keep"
        )

    async def read(self, path: str) -> bytes:
        where = self._where(path)
        argv = ["sh", "-c", READ, "read", path, str(READ_MAX_BYTES)]
        ran = await self.isolation.launch(self, argv, limits=self.limits, keep=None)
        if ran.code == 0:
            return bytes(ran.out.kept)
        said = {
            3: f"there is no file {where} in the sandbox",
            4: f"{where} in the sandbox is not a file",
            5: f"{where} is more than the {READ_MAX_BYTES} bytes read at once: read a part of "
            "it with a command",
        }.get(ran.code) or f"{where} was not read: {ran.err.text().strip()}"
        raise ToolError(said, source="tools")

    async def write(self, path: str, data: bytes) -> None:
        """``data`` at ``path``. A file of the run's skills (under ``SKILLS_PATH``) is written in
        their own folder of the workspace (:attr:`found`), made by the first one."""
        if _within(self._where(path), SKILLS_PATH):
            self.aliases.setdefault(SKILLS_PATH, self.found[SKILLS_PATH])
        argv = ["sh", "-c", WRITE, "write", path]
        ran = await self.isolation.launch(self, argv, limits=self.limits, stdin=data)
        if ran.code != 0:
            raise ToolError(
                f"{self._where(path)} was not written: {ran.err.text().strip()}", source="tools"
            )

    def _where(self, path: str) -> str:
        return posixpath.normpath(posixpath.join(self.cwd, path))

    def _audit(self, command: str, code: int | None, started: float, limit: str | None) -> None:
        """The command recorded: in the log, always; on its run's stream, inside a run."""
        runtime = current()
        labels = self._ref.labels
        record = {
            "user": labels.get(USER) or (runtime.user if runtime is not None else None),
            "tenant": labels.get(TENANT),
            "run": labels.get(RUN),
            "sandbox": self._ref.id,
            "uid": self.uid,
            "command": command[:AUDIT_CHARS],
            "exit_code": code,
            "duration_ms": _since(started),
            "limit": limit,
        }
        logging.getLogger(AUDIT).info(json.dumps(record))
        if runtime is not None:
            runtime.events.custom(COMMAND_EVENT, **record)


class HostSandbox:
    """Workspaces on this machine, through :class:`Isolation` (``name`` ``"host"``): what an
    administrator who allows commands on the host gives them (:func:`isolated_run`), and a
    provider ``sandbox(HostSandbox())`` takes. ``root`` holds the workspaces (else
    :data:`HOST_ROOT`); ``helper`` runs a command as root when the service is not root;
    ``limits`` each command's; ``network`` the administrator's (``"none"``, the default, or
    ``"open"``; a list of hosts is refused: nothing here can enforce one); ``hidden`` the paths
    a command finds empty (else the service's working folder, its home, ``/root`` and
    ``/home``, those that are not above ``root``)."""

    name = "host"

    def __init__(
        self,
        root: str = HOST_ROOT,
        *,
        helper: Sequence[str] = (),
        limits: Limits | None = None,
        network: Literal["none", "open"] = "none",
        hidden: Sequence[str] | None = None,
        uid_base: int = UID_BASE,
        tenant_uids: int = TENANT_UIDS,
        tenants: int = TENANTS,
    ) -> None:
        self.helper = tuple(helper)
        self.limits = limits or Limits()
        if hidden is None:
            ours = [os.getcwd(), str(Path.home()), "/root", "/home"]
            given = _safe(root, "the workspaces' root")
            hidden = [
                p for p in dict.fromkeys(ours) if SAFE_PATH.fullmatch(p) and not _within(given, p)
            ]
        self.isolation = Isolation(
            HostRunner(self.helper),
            root,
            network=network,
            hidden=hidden,
            uid_base=uid_base,
            tenant_uids=tenant_uids,
            tenants=tenants,
        )
        self.key = stable_id("host", self.isolation.root)
        self._isolated = False
        #: why the trial failed here (:meth:`_trial`), once it has
        self._failed: str | None = None
        #: when this process last reaped each tenant's workspaces (``time.monotonic``)
        self._reaped: dict[str, float] = {}
        #: whether this process reaped every tenant's workspaces once (:meth:`first_sweep`)
        self._swept = False
        _LAYERS[self.key] = self

    def cannot_isolate(self) -> str | None:
        """Why commands cannot be isolated on this machine (no Linux, a tool missing, no way to
        switch uid, a trial command that failed: :meth:`_trial`), else ``None``. The trial
        runs once: what it found is kept (unless it ran out of time)."""
        if not sys.platform.startswith("linux"):
            return f"commands are isolated on Linux only, and this is {sys.platform}"
        missing = [t for t in TOOLS if shutil.which(t) is None]
        if missing:
            needed = ", ".join(TOOLS)
            return f"{needed} (util-linux) are needed, and {', '.join(missing)} are missing"
        if self._isolated or self._failed is not None:
            return self._failed
        if self.helper:
            try:
                said = subprocess.run(
                    [*self.helper, "id", "-u"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                said = None
            if said is None or said.returncode != 0 or said.stdout.strip() != "0":
                return f"the helper {' '.join(self.helper)} cannot run a command as root"
        elif os.geteuid() != 0:
            return (
                f"the service runs as uid {os.geteuid()}, not root, and no helper is given "
                "(HostSandbox(helper=...)): it cannot switch a command to a run's own uid"
            )
        why = self._trial()
        self._isolated = why is None
        return why

    def _trial(self) -> str | None:
        """Why a trial command, run as every command runs (:data:`TRIAL`: namespaces of its
        own, the paths hidden, every filesystem but its workspace read-only, limits, an
        unprivileged uid with no capability), failed here, else ``None``: kept, unless it ran
        out of time. Its uid is the one past the runs' range: never a run's, so no run's start
        (which kills what its uid runs) ends it, and it counts against no run's processes."""
        layer = self.isolation
        uid = layer.uid_base + layer.tenants * layer.tenant_uids
        work = f"{layer.root}/.trial-{uuid.uuid4().hex[:12]}"
        variables = {"PATH": PATH, "HOME": work, "TMPDIR": f"{work}/.tmp", "LANG": "C.UTF-8"}
        command = ["sh", "-c", TRIAL_COMMAND, "trellis", str(uid)]
        staged = layer.staged(
            work,
            uid,
            command,
            cwd=work,
            network=layer.network,
            limits=self.limits,
            variables=variables,
        )
        argv = [*self.helper, "sh", "-c", TRIAL, "trellis", layer.root, work, str(uid)]
        try:
            ran = subprocess.run(
                [*argv, *staged],
                capture_output=True,
                text=True,
                env=ROOT_ENV,
                timeout=TRIAL_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired:  # stopped before it removed its workspace: removed
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    [*self.helper, "rm", "-rf", "--", work],
                    capture_output=True,
                    env=ROOT_ENV,
                    timeout=TRIAL_SECONDS,
                    check=False,
                )
            return f"a trial command did not end within {TRIAL_SECONDS} s"
        except OSError as exc:
            ran = subprocess.CompletedProcess(argv, 127, "", str(exc))
        if ran.returncode == 0:
            return None
        said = " ".join(ran.stderr.split())[-300:] or f"exit {ran.returncode}"
        self._failed = f"a trial command could not run isolated: {said}"
        return self._failed

    async def workspace(self, tenant: str, user: str | None, run: str) -> Workspace:
        """The workspace of ``tenant``'s run ``run`` for ``user``, made the first time; inside
        that run, named in its journal (its end removes it) and the tenant's ended runs reaped
        now and then."""
        labels = {RUN: run, TENANT: tenant, USER: user or "", LAYER: self.key}
        box = await self.create(SandboxRef(provider=self.name, id=name_of(run), labels=labels))
        runtime = current()
        if runtime is not None and runtime.run_id == run:
            await self._recorded(runtime, box.ref)
        return box

    async def create(self, ref: SandboxRef, spec: SandboxSpec | None = None) -> Workspace:
        given = spec or SandboxSpec(network=self.isolation.network)
        if isinstance(given.network, tuple):
            raise ConfigurationError(
                "a host sandbox's network is none or open: it cannot limit it to some hosts"
            )
        if given.network == "open" and self.isolation.network == "none":
            raise ConfigurationError(
                "this sandbox asks for the network, and the administrator's network is none "
                "(HostSandbox(network='open') opens it)"
            )
        tenant = ref.labels.get(TENANT)
        if tenant is None:
            raise ConfigurationError(f"a host workspace is a tenant's: {ref.id} names none")
        labels = {**ref.labels, LAYER: self.key}
        maker = await self.maker()
        uid, home, made = await self.isolation.open(tenant, ref.id, labels, maker=maker)
        box = self._box(ref.model_copy(update={"labels": labels}), uid, home, given.network)
        for path, content in given.files.items() if made else ():
            await box.write(path, content.encode() if isinstance(content, str) else content)
        return box

    async def attach(self, ref: SandboxRef) -> Workspace:
        uid, home = await self.isolation.attach(ref.id, maker=await self.maker())
        return self._box(ref, uid, home, self.isolation.network)

    async def delete(self, ref: SandboxRef) -> None:
        await self.isolation.release(ref.id)

    async def orphaned(self, refs: Sequence[SandboxRef]) -> list[SandboxRef]:
        """Of ``refs`` (workspaces whose run no store knows), those whose maker is proven dead,
        released (:data:`ORPHANS`): what a process that died (a crash, a restart) left. The
        files of dead makers no workspace names go too."""
        gone = set(await self.isolation.orphans([r.id for r in refs]))
        return [r for r in refs if r.id in gone]

    def first_sweep(self) -> bool:
        """Whether this is the layer's first reap in this process — then every tenant's
        workspaces are reaped, not only the run's tenant's: what the process before this one
        left, whoever's it was."""
        first, self._swept = not self._swept, True
        return first

    async def maker(self) -> str:
        """This process's maker's name under the root (:data:`MAKER`): a file of the
        service's uid's (:data:`MAKERS`) the process holds locked for its life (a forked one
        takes its own: :func:`_forget_makers`). What a workspace it makes or attaches names, so
        a reaper can prove it dead (:data:`ORPHANS`). ``""`` where none can be held (said in
        the log): its workspaces are never taken for orphans."""
        root = self.isolation.root
        held = _MAKERS.get(root)
        if held is not None and held.pid == os.getpid():
            return held.name
        try:
            folder = await self.isolation.makers(os.geteuid())
            held = await asyncio.to_thread(_hold, root, folder)
        except (ToolError, OSError, ImportError) as exc:
            log.warning(
                "no maker is held under %s: its workspaces stay until a run ends: %s", root, exc
            )
            held = _Held(os.getpid(), "", None)
            _MAKERS[root] = held
        return held.name

    async def labelled(self, labels: Mapping[str, str]) -> list[SandboxRef]:
        return [
            SandboxRef(provider=self.name, id=name, labels=held)
            for name, held in await self.isolation.listed()
            if all(held.get(k) == v for k, v in labels.items())
        ]

    def _box(self, ref: SandboxRef, uid: int, home: str, network: Any) -> Workspace:
        return Workspace(self.isolation, ref, uid, home, limits=self.limits, network=network)

    async def _recorded(self, runtime: Any, ref: SandboxRef) -> None:
        """The run's journal names its workspace (its end removes it: ``sandbox.ended``) unless
        it names a sandbox already; the tenant's ended runs reaped, at most every
        ``REAP_SECONDS``."""
        from trellis.harness.sandbox import REAP_SECONDS, reap  # noqa: PLC0415 - imports this

        journal = runtime.replay.journal
        if journal.sandbox is None:
            journal.sandbox = ref.model_dump(mode="json", exclude_none=True)
            await runtime.progress(now=True)
        tenant, now = runtime.tenant, time.monotonic()
        every = self.first_sweep()
        last = self._reaped.get(tenant)
        if not every and last is not None and now - last < REAP_SECONDS:
            return
        self._reaped[tenant] = now
        harness = runtime.agent.harness

        async def work() -> None:
            await reap(self, harness.runs, tenant=None if every else tenant)

        await harness.writes.submit("sandbox.reap", work, events=runtime.events)


@dataclass(frozen=True, slots=True)
class _Held:
    """A maker this process holds: its pid's, its name (``""``: none), the locked file's fd."""

    pid: int
    name: str
    fd: int | None


#: The maker this process holds under each root (:meth:`HostSandbox.maker`): never closed but
#: with the process, so its lock never ends while it lives.
_MAKERS: dict[str, _Held] = {}
_HOLDING = threading.Lock()


def _hold(root: str, folder: str) -> _Held:
    """A maker under ``root`` made and held: a file of its own in ``folder``, locked (``flock``:
    the lock goes with the process however it ends). Held only when the lock is seen to keep
    another open of the file out and the file is the one locked; else :class:`OSError`."""
    import fcntl  # noqa: PLC0415 - Unix's (the host layer is Linux's alone)

    with _HOLDING:
        held = _MAKERS.get(root)
        if held is not None and held.pid == os.getpid():
            return held
        name = f"{os.geteuid()}/{uuid.uuid4().hex}"
        path = f"{folder}/{name.partition('/')[2]}"
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            probe = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # kept out: held
            else:
                raise OSError(f"a lock on {path} does not keep another open of it out")
            finally:
                os.close(probe)
            if os.stat(path).st_ino != os.fstat(fd).st_ino:
                raise OSError(f"{path} was removed as it was locked")
        except BaseException:
            os.close(fd)
            raise
        held = _Held(os.getpid(), name, fd)
        _MAKERS[root] = held
        return held


def _forget_makers() -> None:
    """In a forked process: its parent's makers are not its own — their files closed here, so
    the parent's end frees them, and its own taken when it first needs one."""
    global _HOLDING  # noqa: PLW0603 - held at the fork by another thread: never released here
    _HOLDING = threading.Lock()
    for held in _MAKERS.values():
        if held.fd is not None:
            with contextlib.suppress(OSError):
                os.close(held.fd)
    _MAKERS.clear()


getattr(os, "register_at_fork", lambda **_: None)(after_in_child=_forget_makers)

#: The host layers made in this process, by their key (``LAYER``): a run's end finds its own.
_LAYERS: weakref.WeakValueDictionary[str, HostSandbox] = weakref.WeakValueDictionary()
#: The host's layer (:func:`use_host`, else one with every default, made when first needed).
_HOST: dict[str, HostSandbox] = {}


def use_host(layer: HostSandbox | None) -> HostSandbox | None:
    """Make ``layer`` the host's (:func:`isolated_run`'s when given none); the one it replaces is
    returned."""
    replaced = _HOST.pop("host", None)
    if layer is not None:
        _HOST["host"] = layer
    return replaced


def host_layer() -> HostSandbox:
    """The host's layer: the one :func:`use_host` gave, else one with every default."""
    if "host" not in _HOST:
        _HOST["host"] = HostSandbox()
    return _HOST["host"]


def layer_of(ref: SandboxRef) -> HostSandbox:
    """The host layer that keeps the workspace ``ref`` names (else the host's)."""
    return _LAYERS.get(ref.labels.get(LAYER, "")) or host_layer()


async def isolated_run(
    tenant: str,
    user: str | None,
    run: str,
    command: str,
    limits: Limits | None = None,
    *,
    timeout: float | None = REMOTE_TIMEOUT_SECONDS,  # noqa: ASYNC109 - the command's
    env: Mapping[str, str] | None = None,
    layer: HostSandbox | None = None,
) -> ExecResult:
    """Run ``command`` on this machine for ``tenant``'s run ``run`` of ``user``: in the run's
    workspace, as its uid, within ``limits`` (else the layer's) and ``timeout`` seconds, with an
    environment of ``env`` and the layer's own only — the entry the host path calls. Refused
    (``ConfigurationError``) when the layer cannot isolate it here: never run as the service's
    own user. Inside the run, its end removes the workspace; outside one, :func:`isolated_end`."""
    held = layer or host_layer()
    why = held.cannot_isolate()
    if why is not None:
        raise ConfigurationError(
            f"commands cannot be isolated on this machine: {why}. Host execution does not run "
            "them as the service's own user"
        )
    box = await held.workspace(tenant, user, run)
    return await box.exec(command, timeout=timeout, env=env, limits=limits)


async def isolated_end(run: str, *, layer: HostSandbox | None = None) -> None:
    """The run ``run`` ended: its processes killed, its workspace deleted, its uid freed."""
    await (layer or host_layer()).isolation.release(name_of(run))


def name_of(run: str) -> str:
    """A run's sandbox name: ``trellis-<run id>``, or its digest for a run id no provider takes
    as a name (at most 63 characters)."""
    name = f"trellis-{run}"
    if len(name) > 63 or not re.fullmatch(r"[A-Za-z0-9_.-]+", run):
        name = f"trellis-{stable_id(run)}"
    return name


def tenant_key(tenant: str) -> str:
    """A tenant's base folder's name: its digest (any tenant id is a safe name)."""
    return f"t-{stable_id('tenant', tenant)}"


def limit_of(code: int, stderr: str) -> str | None:
    """The limit a command that failed hit (``cpu``, ``memory``, ``processes``, ``file``,
    ``files``), by its exit or by what it printed; ``None`` for any other end."""
    if code == 0:
        return None
    if code in EXIT_LIMITS:
        return EXIT_LIMITS[code]
    return next((limit for said, limit in PRINTED_LIMITS if said in stderr), None)


def _since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _safe(path: str, what: str) -> str:
    if not path.startswith("/"):
        raise ConfigurationError(f"{what} is an absolute path, not {path!r}")
    norm = posixpath.normpath(path)
    if not SAFE_PATH.fullmatch(norm):
        raise ConfigurationError(f"{what} {path!r} has characters a shell would split")
    return norm


def _within(path: str, above: str) -> bool:
    """Whether ``above`` is ``path`` or a folder above it."""
    return above in ("/", path) or path.startswith(f"{above}/")


def _maker(maker: str) -> str:
    """``maker`` checked: a maker's name (:data:`MAKER`), or ``""`` for none."""
    if maker and not MAKER.fullmatch(maker):
        raise ConfigurationError(f"{maker!r} is not a maker's name")
    return maker


def _name(name: str) -> str:
    if not NAME.fullmatch(name):
        raise ToolError(f"{name!r} is not a workspace name", source="tools")
    return name


__all__ = [
    "AUDIT",
    "COMMAND_EVENT",
    "HostRunner",
    "HostSandbox",
    "Isolation",
    "Limits",
    "Runner",
    "Workspace",
    "host_layer",
    "isolated_end",
    "isolated_run",
    "layer_of",
    "limit_of",
    "name_of",
    "use_host",
]
