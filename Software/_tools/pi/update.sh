#!/bin/sh
# Bring the plant on the Pi up to date with the committed code: send, copy its life, restart, look whether it wakes up, else go back.
# Usage, from Software/ on your own computer: sh _tools/pi/update.sh user@host
# The first time it asks for the password of the Pi, to allow restarts without one from then on.
set -eu
[ $# -eq 1 ] || { echo "usage: sh _tools/pi/update.sh user@host" >&2; exit 2; }
sent=$(sh _tools/pi/send.sh --stay "$1") || exit 1
printf '%s\n' "$sent"
release=$(printf '%s\n' "$sent" | sed -n 's/^release: //p')
tools="plant/releases/$release/_tools/pi"
ssh "$1" 'sudo -n -l /usr/bin/systemctl stop plant > /dev/null 2>&1' || ssh -t "$1" "sh $tools/allow-restart.sh"

# It goes on when this connection is lost, and what it says stays in update.log
ssh "$1" ": > plant/update.log; nohup setsid sh $tools/switch.sh $release > plant/update.log 2>&1 < /dev/null & tail -n +1 -f --pid=\$! plant/update.log" ||
  echo "the connection was lost; the update goes on by itself" >&2
last=$(ssh "$1" 'tail -n 1 plant/update.log') || { echo "see later how it went: ssh $1 cat plant/update.log" >&2; exit 1; }
case $last in
  ok:*) ;;
  *) echo "NOT updated. $last" >&2; exit 1 ;;
esac
