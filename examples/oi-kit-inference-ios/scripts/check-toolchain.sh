#!/bin/sh
set -eu

require_version() {
    if [ "$2" != "$3" ]; then
        printf 'Expected %s %s, found %s\n' "$1" "$2" "$3" >&2
        exit 1
    fi
}

require_version Xcode 'Xcode 27.2
Build version 27B52' "$(xcodebuild -version)"
metal_version=$(xcrun --toolchain Metal metal --version)
require_version Metal 'Apple metal version 32023.922 (metalfe-32023.922.4)' \
    "$(printf '%s\n' "$metal_version" | head -n 1)"
require_version CMake 'cmake version 4.5.1' "$(cmake --version | head -n 1)"
