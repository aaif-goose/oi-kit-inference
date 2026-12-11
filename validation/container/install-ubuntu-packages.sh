#!/bin/sh
set -eu

. /etc/os-release
sources=$(mktemp --suffix=.list)
trap 'rm -f "$sources"' EXIT
for suite in "$VERSION_CODENAME" "$VERSION_CODENAME-updates" "$VERSION_CODENAME-security"; do
    echo "deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg check-valid-until=no] https://snapshot.ubuntu.com/ubuntu/20261211T000000Z/ $suite main universe" >> "$sources"
done

apt_snapshot() {
    apt-get -o Dir::Etc::sourcelist="$sources" -o Dir::Etc::sourceparts=- \
        -o APT::Update::Error-Mode=any "$@"
}
chmod 644 "$sources"
apt_snapshot update
apt_snapshot install -y --no-install-recommends "$@"
rm -rf /var/lib/apt/lists/*
