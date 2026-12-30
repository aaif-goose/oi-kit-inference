#!/bin/sh
set -eu

. /etc/os-release
snapshot=$(mktemp -d)
trap 'rm -rf "$snapshot"' EXIT
chmod 755 "$snapshot"
mkdir "$snapshot/lists"
sources="$snapshot/sources.list"
for suite in "$VERSION_CODENAME" "$VERSION_CODENAME-updates" "$VERSION_CODENAME-security"; do
    echo "deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261229T000000Z/ $suite main universe" >> "$sources"
done

apt_snapshot() {
    apt-get -o Dir::Etc::sourcelist="$sources" -o Dir::Etc::sourceparts=- \
        -o Dir::State::lists="$snapshot/lists" -o APT::Update::Error-Mode=any "$@"
}
chmod 644 "$sources"
apt_snapshot update
apt_snapshot install -y --no-install-recommends "$@"
