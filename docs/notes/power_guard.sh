#!/bin/zsh
# Pause the extraction (SIGSTOP) when the battery is low, so the charger can catch up; resume (SIGCONT) at a higher level.
# Always resumes on exit. Exits when the extraction ends.
# Usage, from the repo root, next to a running `cm extract --set <set>`:
#   docs/notes/power_guard.sh [LOW %=20] [HIGH %=45] [MAXPAUSE s=2400] [SET=c16]
# The M5 Max's charger falls about 8 W short under full GPU load (docs/pilot-report.md, Operations).
LOW=${1:-20}; HIGH=${2:-45}; MAXPAUSE=${3:-2400}; SET=${4:-c16}
LOG=${0:A:h}/../../data/logs/power-guard.log
PID=$(pgrep -f "bin/cm extract --set $SET$" | head -1)
[ -z "$PID" ] && PID=$(pgrep -f "bin/cm extract --set $SET" | grep -v $$ | head -1)
[ -z "$PID" ] && { echo "no running cm extract --set $SET"; exit 1; }
echo "$(date '+%F %T') guard start pid=$PID low=$LOW high=$HIGH maxpause=$MAXPAUSE" >> $LOG
paused=0; since=0
resume() { [ $paused = 1 ] && kill -CONT $PID 2>/dev/null && echo "$(date '+%F %T') resumed ($1), battery $(pct)%" >> $LOG; paused=0; }
pct() { pmset -g batt | grep -oE '[0-9]+%' | head -1 | tr -d %; }
trap 'resume "guard exit"; exit 0' EXIT INT TERM HUP
while kill -0 $PID 2>/dev/null; do
  b=$(pct)
  if [ $paused = 0 ] && [ $b -le $LOW ]; then
    kill -STOP $PID && paused=1 && since=$(date +%s) && echo "$(date '+%F %T') paused, battery $b% ($(pmset -g batt | grep -oE "'[^']+'" | head -1))" >> $LOG
  elif [ $paused = 1 ] && { [ $b -ge $HIGH ] || [ $(( $(date +%s) - since )) -ge $MAXPAUSE ]; }; then
    resume "battery $b% or max pause"
  fi
  sleep 30
done
echo "$(date '+%F %T') extraction ended; guard exits" >> $LOG
