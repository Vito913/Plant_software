#!/bin/sh
# Set the plant up on the Pi, or bring it up to date after send.sh. Safe to run again: a life that is there stays.
# Usage, on the Pi: sh ~/plant/Software/_tools/pi/setup.sh [--home] [--stick UUID]
#   --home   a simulated body, until the board is there
#   --stick  a USB stick that stays in the Pi and gets the daily copies too; `lsblk -f` shows its UUID. Nothing on it is erased
set -eu
mode= stick=
while [ $# -gt 0 ]; do
  case $1 in
    --home) mode=--home ;;
    --stick) stick=${2:?--stick needs a UUID}; shift ;;
    *) echo "usage: setup.sh [--home] [--stick UUID]" >&2; exit 2 ;;
  esac
  shift
done
case $stick in *[!0-9A-Za-z-]*) echo "that is no UUID: $stick" >&2; exit 2 ;; esac
here=$HOME/plant/Software
life=$HOME/plant-life
cd "$here"

[ "$(uname -m)" = aarch64 ] || { echo "this needs the 64-bit system" >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 13))' || {
  echo "this needs Python 3.13, which Raspberry Pi OS has since Debian 13 (trixie); here is $(python3 --version)" >&2; exit 1; }
python3 -c 'import ensurepip' 2>/dev/null || sudo apt-get install -y python3-venv
[ -x "$HOME/plant/venv/bin/python" ] || python3 -m venv "$HOME/plant/venv"
"$HOME/plant/venv/bin/pip" install --quiet --only-binary :all: --no-deps -r dockerfiles/living.requirements.txt
"$HOME/plant/venv/bin/pip" check > /dev/null || { "$HOME/plant/venv/bin/pip" check >&2; exit 1; }  # the list has to be whole

umask 077
mkdir -p "$life"
if [ ! -f "$life/settings.json" ]; then
  cp configs/living.json "$life/settings.json"
  echo "new settings in $life/settings.json"
fi

if [ -n "$stick" ]; then
  device=/dev/disk/by-uuid/$stick
  mount=/mnt/plant-copies
  [ -b "$device" ] || { echo "no stick with UUID $stick is plugged in" >&2; exit 1; }
  type=$(lsblk -dno FSTYPE "$device")
  case $type in
    vfat|exfat|ntfs) owner=uid=$(id -u),gid=$(id -g),umask=077 ;;  # these keep no owners themselves
    ext2|ext3|ext4|xfs|btrfs|f2fs) owner= ;;
    *) echo "the stick has the file system '$type'; use exfat, vfat, ntfs, ext4, xfs, btrfs or f2fs" >&2; exit 1 ;;
  esac
  # Opened when it is used, so pulling it out or starting without it stops nothing
  line="UUID=$stick $mount $type nofail,noatime,${owner:+$owner,}x-systemd.automount,x-systemd.device-timeout=10 0 0"
  # Whether an entry that is there already, its fields given one by one, does the same
  fits() {
    [ $# -le 6 ] && [ "$2" = "$mount" ] || return 1
    case $1 in *"$stick"|*"$stick\"") ;; *) return 1 ;; esac
    case ",$4," in *,x-systemd.automount,*) ;; *) return 1 ;; esac
    if [ -n "$owner" ]; then
      case ",$4," in *",uid=$(id -u),"*) ;; *) return 1 ;; esac
      case ",$4," in *,umask=077,*) ;; *) return 1 ;; esac
    else
      case ",$4," in *,uid=*|*,gid=*|*,umask=*) return 1 ;; esac
    fi
  }
  there=$(awk -v uuid="$stick" -v at="$mount" '$1 !~ /^#/ && (index($1, uuid) || $2 == at)' /etc/fstab)
  if [ -z "$there" ]; then
    sudo mkdir -p "$mount"
    [ -z "$(tail -c 1 /etc/fstab)" ] || echo | sudo tee -a /etc/fstab > /dev/null  # its last line had no end
    echo "$line" | sudo tee -a /etc/fstab > /dev/null
  elif ! fits $there; then  # it may be yours, so it is not changed here
    printf '%s\n' "/etc/fstab already has this for the stick or for $mount:" "$there" "Put this line in its place, and run this again:" "$line" >&2
    exit 1
  fi
  # The desktop may have opened it in another place, as another user would see it
  other=$(findmnt -no TARGET "$device" | grep -vx "$mount" || true)
  [ -z "$other" ] || sudo umount "$other"
  sudo systemctl daemon-reload
  sudo systemctl restart mnt-plant\\x2dcopies.automount
  if [ -n "$owner" ]; then
    mkdir -p "$mount/plant"
  else
    sudo install -d -o "$(id -u)" -g "$(id -g)" -m 700 "$mount/plant"
  fi
  python3 - "$life/settings.json" "$mount/plant" <<'END'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
path.write_text(json.dumps(json.loads(path.read_text("utf-8")) | {"backup_folder": sys.argv[2]}, indent=2, ensure_ascii=False) + "\n", "utf-8")
END
  echo "daily copies also go to $mount/plant on the stick"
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
echo "to go back: ln -sfn ~/plant/releases/OLDER ~/plant/Software && sudo systemctl restart plant, with one of:" >&2
ls "$HOME/plant/releases" >&2
exit 1
