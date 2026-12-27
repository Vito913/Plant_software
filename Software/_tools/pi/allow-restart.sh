#!/bin/sh
# Let this user stop, start and restart the plant without a password, and nothing else. Run once on the Pi; it asks for the password.
# Undo: sudo rm /etc/sudoers.d/plant-restart
set -eu
rule=$(mktemp)
trap 'rm -f "$rule"' EXIT
tool=/usr/bin/systemctl
echo "$(id -un) ALL=(root) NOPASSWD: $tool stop plant, $tool start plant, $tool restart plant" > "$rule"
sudo visudo -cqf "$rule" || { echo "the rule is not valid; nothing is changed" >&2; exit 1; }
sudo install -o root -g root -m 440 "$rule" /etc/sudoers.d/plant-restart
echo "from now on the plant can be restarted without a password"
