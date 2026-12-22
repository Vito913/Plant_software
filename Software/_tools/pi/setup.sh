#!/bin/sh
# Set the plant up on the Pi, or bring it up to date after send.sh. Safe to run again: a life that is there stays.
# Usage, on the Pi: sh ~/plant/Software/_tools/pi/setup.sh [--home]     --home: a simulated body, until the board is there
set -eu
mode=${1:-}
[ -z "$mode" ] || [ "$mode" = "--home" ] || { echo "usage: setup.sh [--home]" >&2; exit 2; }
here=$HOME/plant/Software
life=$HOME/plant-life
cd "$here"

[ "$(uname -m)" = aarch64 ] || { echo "this needs the 64-bit system" >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 13))' || {
  echo "this needs Python 3.13, which Raspberry Pi OS has since Debian 13 (trixie); here is $(python3 --version)" >&2; exit 1; }
python3 -c 'import ensurepip' 2>/dev/null || sudo apt-get install -y python3-venv
[ -x "$HOME/plant/venv/bin/python" ] || python3 -m venv "$HOME/plant/venv"
"$HOME/plant/venv/bin/pip" install --quiet --only-binary :all: --no-deps -r dockerfiles/living.requirements.txt

umask 077
mkdir -p "$life"
if [ ! -f "$life/settings.json" ]; then
  cp configs/living.json "$life/settings.json"
  echo "new settings in $life/settings.json"
fi

[ "$(timedatectl show -p NTPSynchronized --value)" = yes ] || echo "WARNING: the clock is not set from the network yet"
sed "s|@USER@|$(id -un)|; s|@HOME@|$HOME|g; s|@MODE@|$mode|" _tools/pi/plant.service | sudo tee /etc/systemd/system/plant.service > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable --quiet plant
sudo systemctl restart plant
for _ in $(seq 60); do
  if curl -fs -m 2 http://127.0.0.1:8080/health > /dev/null; then echo "the plant is awake"; exit 0; fi
  sleep 1
done
echo "the plant did not wake up; see: journalctl -u plant -n 50" >&2
exit 1
