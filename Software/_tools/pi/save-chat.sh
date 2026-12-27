#!/bin/sh
# Save the whole talk on Discord on this computer, with what the plant felt at each answer. Nothing of it stays on the Pi.
# Usage, from Software/ on your own computer: sh _tools/pi/save-chat.sh user@host [--codes] [FOLDER]
#   --codes   P1, P2 instead of names, for research; who-is-who.json tells who they are, so keep that file to yourself
set -eu
[ $# -ge 1 ] || { echo "usage: sh _tools/pi/save-chat.sh user@host [--codes] [FOLDER]" >&2; exit 2; }
host=$1 codes=; shift
[ "${1-}" != --codes ] || { codes=--codes; shift; }
folder=${1:-$HOME/plant-chats/$(date +%Y-%m-%d-%H%M%S)}
[ ! -e "$folder" ] || { echo "$folder is there already" >&2; exit 1; }
umask 077
packed=$(mktemp)
trap 'rm -f "$packed"' EXIT
ssh "$host" "codes=$codes"'
  set -eu; umask 077; cd ~/plant/Software
  out=$(mktemp -d); trap "rm -rf \"$out\"" EXIT
  ~/plant/venv/bin/python -m src.living.export --config ~/plant-life/settings.json --out "$out" $codes >&2
  tar -c -C "$out" .' > "$packed"
mkdir -p "$folder"
tar -x -f "$packed" -C "$folder"
echo "saved in $folder"
