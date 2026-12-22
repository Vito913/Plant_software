#!/bin/sh
# Copy the committed code and the two keys to the Pi. Usage, from Software/: sh _tools/pi/send.sh user@host
# Then, on the Pi: sh ~/plant/Software/_tools/pi/setup.sh
set -eu
[ $# -eq 1 ] || { echo "usage: sh _tools/pi/send.sh user@host" >&2; exit 2; }
[ -d src/living ] || { echo "run this from Software/" >&2; exit 2; }
[ -z "$(git status --porcelain -- src configs _shared _tools dockerfiles)" ] || { echo "commit your changes first" >&2; exit 1; }

echo "code: $(git log -1 --format='%h %s')"
# Unpacked beside the old code and then swapped, so that a lost connection leaves the old one whole
git archive --format=tar HEAD src configs _shared _tools dockerfiles | ssh "$1" '
  set -eu; umask 077
  mkdir -p ~/plant/Software/.secrets ~/plant/new; rm -rf ~/plant/new/*
  tar -xf - -C ~/plant/new
  for part in src configs _shared _tools dockerfiles; do
    rm -rf ~/plant/Software/$part; mv ~/plant/new/$part ~/plant/Software/$part
  done'
for key in claude_key discord_token; do
  if [ -f ".secrets/$key" ]; then
    ssh "$1" "umask 077; cat > ~/plant/Software/.secrets/$key" < ".secrets/$key"
    echo "sent: $key"
  fi
done
