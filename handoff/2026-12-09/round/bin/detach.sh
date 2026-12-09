#!/bin/bash
# usage: detach.sh <launcher> args...   starts it with setsid nohup; prints the launcher's pid
# (read from $A/pids/<name>.pid once written). Waits on nothing.
A=/tmp/claude-0/-home-user/c85e600a-b36a-58dc-a771-cec79b61f83b/scratchpad/a2a
setsid nohup "$@" >/dev/null 2>&1 < /dev/null &
