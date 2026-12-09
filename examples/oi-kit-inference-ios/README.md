# oi-kit-inference iOS demo

A minimal SwiftUI application that downloads MLX-format SafeTensors model
repositories from Hugging Face, keeps them in an app-local cache, and streams
oi-kit-inference generation to the screen.

Bootstrap verifies the SHA-256 of the XcodeGen 2.49.0 release bundle and uses
it to generate the Xcode project from `project.yml`. The app uses
[Swift Hugging Face 1.0.2](https://github.com/huggingface/swift-huggingface/releases/tag/1.0.2)
for resumable snapshot downloads and the Hugging Face cache layout. The project
spec pins the package commit. XcodeGen copies the checked-in
[`Package.resolved`](Package.resolved) into the generated workspace, and
bootstrap resolves only those revisions. The app uses HTTP downloads with the
optional Xet trait disabled.

## Prerequisites

| Tool | Required version |
| --- | --- |
| Xcode | 27.2, build `27B52`, selected via `xcode-select` or `DEVELOPER_DIR` |
| Xcode Metal Toolchain | Apple Metal 32023.922, compiler build `metalfe-32023.922.4` |
| CMake | 4.5.1 |
| Rust | The workspace [toolchain](../../rust-toolchain.toml), with the `aarch64-apple-ios` target |

Install the Metal component for the selected Xcode with
`xcodebuild -downloadComponent MetalToolchain`. The app targets iOS 17.0.

## Generate and run

From this directory:

```sh
./scripts/bootstrap.sh
open OiKitInferenceDemo.xcodeproj
```

Select your development team and an attached iPhone, then run the
`OiKitInferenceDemo` scheme. The generated project and native build products remain
ignored by Git.

Enter an MLX-format repository as `owner/model@commit`, using its full
40-character commit SHA. Copyable model pins are listed below.

| Model | Repository and revision |
| --- | --- |
| Default | `mlx-community/LFM2.5-1.2B-Instruct-4bit@dee2f8a2786e6648bb644a7ca40652842490034b` |
| Smaller device smoke test | `mlx-community/Qwen2.5-0.5B-Instruct-4bit@a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3` |

The downloader fetches model configuration, tokenizer assets, chat templates
and SafeTensors weights at the selected commit. Public repositories need no token.
After generation, the status line reports model load time, time to first token,
and decode throughput in tokens per second.

## Architecture

- `ModelStore` owns the Hugging Face cache index and the screen state.
- `OiKitInferenceEngine` wraps a small C ABI exposed by the Rust `staticlib` crate.
- The native crate and its MLX/Metal dependencies are enabled only for iOS
  targets, so host workspace builds do not compile an unusable platform bridge.
- Each loaded model lives on one dedicated Rust thread. Loading and generation
  therefore preserve MLX's thread-affine runtime state while Swift remains
  asynchronous.
- The bridge uses checkpoint generation defaults, falling back to oi-kit-inference's
  defaults and a 256-token limit when the checkpoint declares no limit.
- Model weights are fully resident. This is the normal fast path for the small
  mobile models this demo targets.

The Hugging Face cache is under the application's `Library/Application Support`
directory and is excluded from device backups. The app discovers complete model
snapshots from that cache at launch rather than relying on persisted absolute
sandbox paths. Deleting a model in the UI removes its repository cache.
