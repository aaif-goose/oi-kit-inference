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
    # Only the package indexes are needed; the snapshot service answers bursts
    # of requests with transient errors, which Error-Mode=any makes fatal.
    apt-get -o Dir::Etc::sourcelist="$sources" -o Dir::Etc::sourceparts=- \
        -o Dir::State::lists="$snapshot/lists" -o APT::Update::Error-Mode=any \
        -o Acquire::Retries=5 -o Acquire::Languages=none \
        -o Acquire::IndexTargets::deb::CNF::DefaultEnabled=false "$@"
}
chmod 644 "$sources"
apt_snapshot update
apt_snapshot install -y --no-install-recommends "$@"
