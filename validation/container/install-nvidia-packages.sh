#!/bin/sh
set -eu

inputs=$(cd "$(dirname "$0")" && pwd)
packages=$(mktemp -d)
trap 'rm -rf "$packages"' EXIT
cd "$packages"
for manifest in "$@"; do
    while read -r _ file; do
        curl --fail --silent --show-error --location --retry 3 --output "$file" \
            "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/$file"
    done < "$inputs/$manifest"
    sha256sum --check "$inputs/$manifest"
done
sh "$inputs/install-ubuntu-packages.sh" --allow-downgrades "$packages"/*.deb
/usr/local/cuda-13.2/bin/nvcc --version | grep -F 'V13.2.86'
