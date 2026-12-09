# Shared by the run_<suite>.sh launchers. Sourced, never run. Holds no key: each launcher reads
# the key itself and passes it in the process environment only (never on a command line).
# No `set -x` anywhere: the launchers export the key.
set +x
A=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a
KEYFILE=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/haiku2/key
CODE=${CHECKOUT:-/home/user/wt-skills}  # the checkout: cd and PYTHONPATH=$CODE/src:$CODE
PY=/home/user/wt-skills/.venv/bin/python  # the shared venv; PYTHONPATH picks the checkout
MODEL=claude-haiku-5-5
# Kimi Code: the harness accepts >=2.8.1,<2.9 (src/trellis/harness/compat.py:43): 2.8.1 in its own prefix
# /home/user/kimi281 (as .github/actions/setup/action.yml:74 installs it).
KIMI_BIN_DEFAULT=/home/user/kimi281/bin/kimi

# arm -> "adapter variant"
arm_of() {
  case "$1" in
    react) echo "react main" ;;
    react-deep) echo "react deep" ;;
    langgraph|graph|deepagents|openai|claude|kimi) echo "$1 main" ;;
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
