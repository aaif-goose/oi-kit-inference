#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
EXAMPLE_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

cd "$EXAMPLE_DIR"
generator_version=2.49.1
generator_dir=$(mktemp -d)
trap 'rm -rf "$generator_dir"' EXIT
(
    cd "$generator_dir"
    curl -fsSL "https://github.com/yonaskolb/XcodeGen/releases/download/$generator_version/xcodegen.artifactbundle.zip" -o generator.zip
    echo "ff0f326038509375ba0406181d6c3c395250c0a451e0a4cf4e7f918a6ee27529  generator.zip" | shasum -a 256 -c -
    unzip -q generator.zip
)
"$generator_dir/xcodegen.artifactbundle/xcodegen-$generator_version-macosx/bin/xcodegen" generate
xcodebuild -resolvePackageDependencies -onlyUsePackageVersionsFromResolvedFile \
    -project OiKitInferenceDemo.xcodeproj -scheme OiKitInferenceDemo

if ! rustup target list --installed | grep -qx aarch64-apple-ios; then
    rustup target add aarch64-apple-ios
fi

"$SCRIPT_DIR/build-native.sh"
echo "Generated $EXAMPLE_DIR/OiKitInferenceDemo.xcodeproj"
