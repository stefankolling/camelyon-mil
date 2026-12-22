#!/bin/zsh
# Pause the extraction (SIGSTOP) when the battery is low, so the charger can catch up; resume (SIGCONT) at a higher
# level, or after MAXPAUSE seconds at most. Always resumes on exit. Exits when the extraction ends.
# Usage, next to a running `cm extract --set <set>`:
#   docs/notes/power_guard.sh [LOW %=20] [HIGH %=45] [MAXPAUSE s=1500] [SET=c16]
# The M5 Max's charger falls about 8 W short under full GPU load (docs/pilot-report.md, Operations).
# - The PID is the one `cm extract` writes into its lock, data/logs/extract-<set>.lock. The lock must be held (a run
#   killed with -9 leaves its PID in the file, unlocked), and the PID alive and a python process running `extract`,
#   so a wrapper (caffeinate, time, uv, zsh -c) or a reused PID is never stopped. The lock check takes the lock for
#   an instant if it is free, and releases it at once.
# - MAXPAUSE stays at or below 1500 s. The downloader gives up after an outage of 1800 s (config.NET_MAX_OUTAGE_S),
#   timed on a monotonic clock, and that clock runs on while the process is stopped. A pause that lands inside an
#   outage counts against it; a pause of over 1800 s would stop the run at the next network error (cleanly: the
#   same command resumes it).
# - Each pause and resume is logged to data/logs/power-guard.log and to the run's own log, data/logs/extract-<set>.log.
# - If the guard dies while the run is paused (kill -9, say), the run stays stopped. Resume it by hand:
#     kill -CONT <pid>      (the PID is in data/logs/extract-<set>.lock and in the guard's "guard start" line)
# CM_ROOT overrides the repo root, as for `cm`.
LOW=${1:-20}; HIGH=${2:-45}; MAXPAUSE=${3:-1500}; SET=${4:-c16}
LOGS=${CM_ROOT:-${0:A:h:h:h}}/data/logs
LOG=$LOGS/power-guard.log; RUNLOG=$LOGS/extract-$SET.log; LOCK=$LOGS/extract-$SET.lock
PID=$(head -1 $LOCK 2>/dev/null | tr -dc 0-9)
if [[ -z $PID ]] || ! kill -0 $PID 2>/dev/null; then
  echo "no running cm extract --set $SET: no live PID in $LOCK"; exit 1
fi
python3 -c 'import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(0)
fcntl.flock(fd, fcntl.LOCK_UN)
sys.exit(3)' $LOCK
case $? in   # 0: held by a run; 3: free, so the PID in it is stale
  0) ;;
  3) echo "no running cm extract --set $SET (stale lock file: $LOCK is not locked; pid $PID)"; exit 1 ;;
  *) echo "cannot check the lock on $LOCK"; exit 1 ;;
esac
if [[ $(ps -o comm= -p $PID) != *python* || $(ps -o args= -p $PID) != *extract* ]]; then
  echo "pid $PID in $LOCK is not a python process running cm extract: $(ps -o args= -p $PID)"; exit 1
fi
note() {   # to the guard's log, and to the run's log in its own format (UTC, ISO 8601)
  echo "$(date '+%F %T') $1" >> $LOG
  echo "$(date -u '+%Y-%m-%dT%H:%M:%S+00:00') power guard: $1" >> $RUNLOG
}
echo "$(date '+%F %T') guard start pid=$PID set=$SET low=$LOW high=$HIGH maxpause=$MAXPAUSE" >> $LOG
paused=0; since=0
pct() { pmset -g batt | grep -oE '[0-9]+%' | head -1 | tr -d %; }
resume() { [ $paused = 1 ] && kill -CONT $PID 2>/dev/null && note "resumed pid $PID ($1), battery $(pct)%"; paused=0; }
trap 'resume "guard exit"; exit 0' EXIT INT TERM HUP
while kill -0 $PID 2>/dev/null; do
  b=$(pct)
  if [ $paused = 0 ] && [ $b -le $LOW ]; then
    kill -STOP $PID && paused=1 && since=$(date +%s) && note "paused pid $PID, battery $b% ($(pmset -g batt | grep -oE "'[^']+'" | head -1))"
  elif [ $paused = 1 ] && { [ $b -ge $HIGH ] || [ $(( $(date +%s) - since )) -ge $MAXPAUSE ]; }; then
    resume "battery $b% or max pause"
  fi
  sleep 30
done
echo "$(date '+%F %T') extraction ended; guard exits" >> $LOG
