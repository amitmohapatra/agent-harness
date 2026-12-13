#!/bin/bash
# usage: detach.sh <launcher> args...   starts it with setsid nohup; prints the launcher's pid
# (read from $A/pids/<name>.pid once written). Waits on nothing.
A=${A2A_HOME:?set A2A_HOME}
setsid nohup "$@" >/dev/null 2>&1 < /dev/null &
