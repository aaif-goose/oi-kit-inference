#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
EXAMPLE_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

cd "$EXAMPLE_DIR"
generator_version=2.49.0
generator_dir=$(mktemp -d)
trap 'rm -rf "$generator_dir"' EXIT
(
    cd "$generator_dir"
    curl -fsSL "https://github.com/yonaskolb/XcodeGen/releases/download/$generator_version/xcodegen.artifactbundle.zip" -o generator.zip
    echo "06e03a845e559e433f7f74e44c95f40e098ce0a0b9eb55a46fccabd83ed0db18  generator.zip" | shasum -a 256 -c -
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
