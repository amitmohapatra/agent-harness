# Shared by the run_<suite>.sh launchers. Sourced, never run. Holds no key: each launcher reads
# the key itself and passes it in the process environment only (never on a command line).
# No `set -x` anywhere: the launchers export the key.
set +x
A=${A2A_HOME:?set A2A_HOME}
KEYFILE=${A2A_KEYFILE:?set A2A_KEYFILE}
CODE=${CHECKOUT:?set CHECKOUT}  # the checkout: cd and PYTHONPATH=$CODE/src:$CODE
PY=${A2A_PY:-$CODE/.venv/bin/python}  # the shared venv (every worktree's .venv links it); PYTHONPATH picks the checkout
MODEL=claude-haiku-5-5
# Kimi Code: the harness accepts >=2.8.1,<2.9 (src/trellis/harness/compat.py:43): 2.8.1 in its own prefix
# /home/user/kimi281 (as .github/actions/setup/action.yml:74 installs it).
KIMI_BIN_DEFAULT=${A2A_KIMI_BIN:-/home/user/kimi281/bin/kimi}

# arm -> "adapter variant"
arm_of() {
  case "$1" in
    react) echo "react main" ;;
    react-deep) echo "react deep" ;;
    langgraph|graph|deepagents|openai|claude|kimi) echo "$1 main" ;;
    openai-sandbox) echo "openai sandbox-agent" ;;  # the SDK's SandboxAgent in Docker (complex only)
    *) echo "unknown arm $1" >&2; return 2 ;;
  esac
}

# Strip this machine's environment down to what a run needs: every variable not on the keep list
# is unset (names are never printed). Kept: the agent proxy and its CA, locale, PATH (reset below).
strip_env() {
  local v
  for v in $(compgen -e); do
    case "$v" in
      HTTPS_PROXY|https_proxy|NO_PROXY|no_proxy|SSL_CERT_FILE|REQUESTS_CA_BUNDLE|NODE_EXTRA_CA_CERTS|CURL_CA_BUNDLE|LANG|LC_ALL|TERM) ;;
      *) unset "$v" ;;
    esac
  done
  # HTTP_PROXY is not supported by the agent proxy (only HTTPS_PROXY): never set
  export PATH=$CODE/.venv/bin:/opt/node22/bin:/usr/local/bin:/usr/bin:/bin
}

# Per-process private folders: HOME, XDG (the Claude CLI's config folder is
# $XDG_DATA_HOME/trellis/claude/u_*: adapters/claude.py:1905-1912), temp, CLI work roots.
private_dirs() {  # $1 = run folder
  local R=$1
  mkdir -p "$R"/home "$R"/xdg-data "$R"/xdg-state "$R"/xdg-config "$R"/xdg-cache "$R"/tmp "$R"/claude "$R"/kimi
  export HOME="$R/home" XDG_DATA_HOME="$R/xdg-data" XDG_STATE_HOME="$R/xdg-state"
  export XDG_CONFIG_HOME="$R/xdg-config" XDG_CACHE_HOME="$R/xdg-cache" TMPDIR="$R/tmp"
  export CLAUDE_RUN_ROOT="$R/claude" KIMI_RUN_ROOT="$R/kimi"
  export PYTHONPATH=$CODE/src:$CODE PYTHONDONTWRITEBYTECODE=1
  export HF_HUB_OFFLINE=1 KIMI_DISABLE_TELEMETRY=1
}

# The route: Anthropic's own API (LangChain arms: ChatAnthropic, gateways.py:318-322; openai arm:
# its OpenAI-compatible /v1; Kimi: its anthropic provider, complex.py:4806-4820).
route_env() {  # $1 = adapter ; key in $K
  export LLM_BASE_URL=https://api.anthropic.com/v1 LLM_API_KEY="$K"
  if [ "$1" = claude ]; then
    # the CLI inherits the process environment (complex.target_of passes only the reply limit):
    # this key, the one model in every slot, no other traffic (as freeconv.claude_route sets)
    export ANTHROPIC_API_KEY="$K"
    export ANTHROPIC_MODEL=$MODEL ANTHROPIC_SMALL_FAST_MODEL=$MODEL
    export ANTHROPIC_DEFAULT_HAIKU_MODEL=$MODEL ANTHROPIC_DEFAULT_SONNET_MODEL=$MODEL ANTHROPIC_DEFAULT_OPUS_MODEL=$MODEL
    export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1 DISABLE_ERROR_REPORTING=1
  fi
  if [ "$1" = kimi ]; then
    export KIMI_BIN="${KIMI_BIN_OVERRIDE:-$KIMI_BIN_DEFAULT}"
  fi
}

utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
load() { cut -d' ' -f1-3 /proc/loadavg; }
sha() { git -C "$CODE" rev-parse --short=8 HEAD 2>/dev/null; }

# A process's out folder made ready to (re)start: its gzipped rows and requests unzipped (a
# resume reads them plain; wave.sh gzips them again once the wave is accepted), refused when a
# file is there both plain and gzipped, or when the folder holds a run of another commit than
# EXPECT_SHA (an old round's folder is never resumed or mixed in: use a new NAME).
ready_out() {  # $1 = out folder
  local O=$1 f got
  for f in run.jsonl run.requests.jsonl run.replaced.jsonl; do
    if [ -f "$O/$f.gz" ]; then
      [ -f "$O/$f" ] && { echo "refused: $O/$f both plain and gzipped"; return 2; }
      gunzip "$O/$f.gz" || return 2
    fi
  done
  if [ -f "$O/run.json" ] && [ -n "${EXPECT_SHA:-}" ]; then
    got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("sha") or "")' "$O/run.json")
    case "$got" in "${EXPECT_SHA}"*|"") ;; *) echo "refused: $O ran at $got, not $EXPECT_SHA: a new NAME"; return 2;; esac
  fi
  return 0
}

# Run a suite's process(es): go <cases> <cap> <seconds> [flags...] is the launcher's own
# (one runner process, its output appended to $LOG). The claude and kimi arms run one process
# per case, each starting with no CLI folders: the last case's $R/claude and $R/kimi (its
# working folder, complex.work_folder: <root>/cwd, and Kimi's home <root>/home) are moved to
# $R/cases/<id>/ when it ends. Each case's folders are its own, at the SAME path, so the CLI's
# prompt (which names its working folder) and so its prompt cache stay as one case's to the
# next. HOME and XDG stay the process's; the Claude config folder is per user and so per case
# already (adapters/claude.py:1834-1840, complex.py:5390). The case ids are percase.py's
# (accept.py's), the cap what percase.py says is left, the launcher's TMO shared out as a
# deadline. Every other arm: one process for all its cases, as before.
drive() {  # $1 suite $2 arm $3 adapter $4 cases $5 cap $6 tmo, then the runner's flags
  local suite=$1 arm=$2 adapter=$3 cases=$4 cap=$5 tmo=$6 id left rc=0 end now ids
  shift 6
  # a relaunch of a packed run (wave.sh packs xdg-data/ once kept): the CLIs' sessions unpacked
  # first, so accept.py and blockers.py read every case's, the earlier ones too
  local tgz
  for tgz in "$R"/xdg-data-*.tgz; do
    [ -f "$tgz" ] || continue
    tar -xzf "$tgz" -C "$R" && rm -f "$tgz" || { echo "refused: $tgz not unpacked" >> "$LOG"; return 2; }
  done
  if [ "$adapter" != claude ] && [ "$adapter" != kimi ]; then
    go "$cases" "$cap" "$tmo" "$@"; return $?
  fi
  end=$(( $(date +%s) + tmo ))
  ids=$(cd "$CODE" && CHECKOUT=$CODE PYTHONDONTWRITEBYTECODE=1 "$PY" "$A/bin/percase.py" todo "$suite" "$arm" "${cases:--}" "$O" "$@") || return 9
  echo "== per case: $(echo "$ids" | grep -c .) cases to run" >> "$LOG"
  for id in $ids; do
    left=$(cd "$CODE" && CHECKOUT=$CODE PYTHONDONTWRITEBYTECODE=1 "$PY" "$A/bin/percase.py" left "$suite" "$cap" "$O") \
      || { echo "== cap $cap reached before $id" >> "$LOG"; rc=0; break; }
    now=$(date +%s); [ "$now" -lt "$end" ] || { echo "== TMO reached before $id" >> "$LOG"; rc=124; break; }
    [ -e "$R/claude" ] || [ -e "$R/kimi" ] && { echo "== $R/claude or $R/kimi left by an earlier process: moved to $R/cases/_before-$id" >> "$LOG"; mkdir -p "$R/cases/_before-$id"; mv "$R/claude" "$R/kimi" "$R/cases/_before-$id/" 2>/dev/null; }
    go "$id" "$left" "$(( end - now ))" "$@"; rc=$?
    mkdir -p "$R/cases/$id"; mv "$R/claude" "$R/kimi" "$R/cases/$id/" 2>/dev/null
    echo "== case $id exit $rc" >> "$LOG"
    [ $rc -eq 124 ] && break  # the deadline: what is left is reported missing by accept.py
  done
  return $rc
}
