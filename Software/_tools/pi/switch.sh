#!/bin/sh
# Change the plant to a version that send.sh --stay brought here, and go back by itself when that does not wake up.
# update.sh starts it on the Pi, apart from the connection, so that a lost connection leaves nothing half done.
# Usage: sh switch.sh RELEASE   (a folder in ~/plant/releases). The last line it writes begins with "ok:", "back:" or "failed:"
set -eu
umask 077
plant=$HOME/plant
life=$HOME/plant-life
copies=$HOME/plant-life-copies
list=dockerfiles/living.requirements.txt
wakes_in=${WAKES_IN:-200}   # seconds; the service itself waits up to 90 for the clock
steady=${STEADY:-20}        # seconds that it has to stay awake

failed() { echo "failed: $*"; exit 1; }
[ $# -eq 1 ] || failed "usage: switch.sh RELEASE"
new=$plant/releases/$1
[ -d "$new/src/living" ] || failed "there is no version $1"
exec 9> "$plant/switch.lock"
flock -n 9 || failed "another update is going on"

process() { systemctl show plant -p MainPID --value; }
where() { readlink "/proc/$(process)/cwd" 2> /dev/null || true; }
old=$(where)
[ -n "$old" ] || old=$(readlink -f "$plant/Software")
[ -d "$old/src/living" ] || failed "the version that is there now was not found"
[ "$old" != "$new" ] || { echo "ok: $1 is awake already"; exit 0; }
cmp -s "$old/_tools/pi/plant.service" "$new/_tools/pi/plant.service" ||
  failed "this version starts in another way. Run setup.sh once instead, see docs/living.md; nothing is changed"

# Asking for what is so already changes nothing, and shows whether it may
if systemctl is-active --quiet plant; then ask=start; else ask=stop; fi
sudo -n systemctl $ask plant 2> /dev/null || failed "it may not restart the plant yet: run allow-restart.sh once; nothing is changed"

# Everything that needs the network comes before the plant is stopped, also what going back needs
parts=
if ! cmp -s "$old/$list" "$new/$list"; then
  parts=$(mktemp -d)
  trap 'rm -rf "$parts"' EXIT
  for one in "$old" "$new"; do
    "$plant/venv/bin/pip" download --quiet --only-binary :all: --no-deps -d "$parts" -r "$one/$list" ||
      failed "the packages could not be fetched; nothing is changed"
  done
fi
fit() { [ -z "$parts" ] || "$plant/venv/bin/pip" install --quiet --no-index --find-links "$parts" --no-deps -r "$1/$list"; }
point_to() { rm -f "$plant/link" && ln -s "releases/$(basename "$1")" "$plant/link" && mv -T "$plant/link" "$plant/Software"; }
is_awake() { [ "$(where)" = "$1" ] && curl -fs -m 5 http://127.0.0.1:8080/health > /dev/null; }
wakes() {
  waited=0
  until is_awake "$1"; do
    [ "$waited" -lt "$wakes_in" ] || return 1
    sleep 1; waited=$((waited + 1))
  done
  first=$(process); sleep "$steady"
  [ "$(process)" = "$first" ] && is_awake "$1"
}

stamp=$(date -u +%Y%m%d-%H%M%S)
copy=$copies/$stamp-$(basename "$old")
lived=
go_back() {
  echo "$*; going back to $(basename "$old")"
  sudo -n systemctl stop plant || failed "the plant could not be stopped. Its life from before is in $copy"
  if [ -n "$lived" ]; then  # the new version may have written what the old one cannot read
    mv "$life" "$copies/failed-$stamp" && cp -a "$copy" "$life" || failed "the life could not be put back. It is in $copy"
  fi
  point_to "$old" && fit "$old" && sudo -n systemctl start plant && wakes "$old" ||
    failed "the old version did not wake up either. Its life from before is in $copy; see: journalctl -u plant -n 50"
  echo "back: the old version is awake again, with its life"
  exit 1
}

echo "stopping $(basename "$old")"
sudo -n systemctl stop plant || failed "the plant could not be stopped"
mkdir -p "$copies" && cp -a "$life" "$copy" && diff -r "$life" "$copy" > /dev/null || go_back "its life could not be copied"
echo "its life is copied to $copy"
fit "$new" || go_back "the packages do not fit"
point_to "$new" || go_back "the new version could not be put in its place"
lived=yes
sudo -n systemctl start plant || go_back "it could not be started"
echo "starting $1"
wakes "$new" || go_back "it did not wake up"

# The last five copies stay. They still hold what people let it forget since
ls -d "$copies"/2* | sort | head -n -5 | while read -r one; do rm -rf "$one"; done
echo "ok: $1 is awake"
