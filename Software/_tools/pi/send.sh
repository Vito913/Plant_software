#!/bin/sh
# Copy the committed code and the two keys to the Pi. Usage, from Software/: sh _tools/pi/send.sh [--stay] user@host
# Then, on the Pi: sh ~/plant/Software/_tools/pi/setup.sh
#   --stay   only bring the version there; the next start is still of the old one. update.sh uses this
#
# On the Pi, ~/plant/Software is a link to one whole version in ~/plant/releases, and ~/plant/secrets holds the keys of all.
set -eu
stay=
[ "${1-}" != --stay ] || { stay=yes; shift; }
[ $# -eq 1 ] || { echo "usage: sh _tools/pi/send.sh [--stay] user@host" >&2; exit 2; }
[ -d src/living ] || { echo "run this from Software/" >&2; exit 2; }
[ -z "$(git status --porcelain -- src configs _shared _tools dockerfiles)" ] || { echo "commit your changes first" >&2; exit 1; }

echo "code: $(git log -1 --format='%h %s')"
code=$(mktemp)
trap 'rm -f "$code"' EXIT
git archive --format=tar HEAD src configs _shared _tools dockerfiles > "$code"
release=$(date -u +%Y%m%d-%H%M%S)-$(git log -1 --format=%h)
sum=$(sha256sum < "$code")
# The new version is made whole beside the old one; only then the link moves to it, in one step.
# The sum is checked because a lost connection looks like the end of the file.
ssh "$1" "release=$release sum='$sum' stay=$stay"'
  set -eu; umask 077
  mkdir -p ~/plant/releases ~/plant/secrets; cd ~/plant
  rm -rf releases/*.partial code.tar link; new=releases/$release.partial
  cat > code.tar
  [ "$(sha256sum < code.tar)" = "$sum" ] || { echo "the code did not arrive whole; nothing is changed" >&2; exit 1; }
  mkdir "$new"; tar -xf code.tar -C "$new"; rm code.tar
  ln -s ../../secrets "$new/.secrets"
  mv "$new" "releases/$release"
  if [ -n "$stay" ]; then
    [ -L Software ] || { echo "nothing was set up here yet: send it without --stay, and run setup.sh" >&2; exit 1; }
    exit 0
  fi
  ln -s "releases/$release" link
  if [ -d Software ] && [ ! -L Software ]; then  # as it was sent before there were releases; it is kept
    [ ! -d Software/.secrets ] || [ -L Software/.secrets ] || cp -a Software/.secrets/. secrets/
    chmod 700 secrets
    old=releases/before-$release
    mv Software "$old"; mv -T link Software || { mv "$old" Software; exit 1; }
  else
    mv -T link Software
  fi
  # The last three stay, for going back, and the one that is awake now, which still reads from its folder
  awake=$(readlink "/proc/$(systemctl show plant -p MainPID --value)/cwd" || true)
  ls -d releases/2* | sort | head -n -3 | while read -r old; do [ "$HOME/plant/$old" = "$awake" ] || rm -rf "$old"; done' < "$code"
for key in claude_key discord_token; do
  if [ -f ".secrets/$key" ]; then
    # Its size is checked for the same reason, so that half a key never replaces a good one
    ssh "$1" "key=$key size=$(($(wc -c < ".secrets/$key")))"'
      set -eu; umask 077; cd ~/plant/secrets
      cat > "$key.partial"
      [ "$(wc -c < "$key.partial")" -eq "$size" ] || { rm "$key.partial"; echo "$key did not arrive whole; the old one stays" >&2; exit 1; }
      mv "$key.partial" "$key"' < ".secrets/$key"
    echo "sent: $key"
  fi
done
echo "release: $release"
