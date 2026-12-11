# MLX C API documentation sources

This directory contains the Doxygen configuration and supporting files for the
vendored MLX C API reference. It is not the oi-kit-inference user guide and is not built
as part of a normal Cargo build.

Rust users should consult `oi-kit-inference` Rustdoc and the [oi-kit-inference documentation
index](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/README.md). Backend implementers working directly with
MLX may also need the `safemlx` Rustdoc. The rendered upstream C reference is
available from the [MLX C documentation](https://ml-explore.github.io/mlx-c/).

Build the HTML reference from this directory with Doxygen 1.18.0 and Python
3.13.18. Verify the archive for your platform before placing `doxygen` on
`PATH`. [Doxygen 1.18.0 release](https://github.com/doxygen/doxygen/releases/tag/Release_1_18_0)

| Doxygen archive | SHA-256 |
| --- | --- |
| `doxygen-1.18.0-mac-arm.zip` | `31d1c74467a9f6f456b4e6a4eff0c03e93d1ffa92da5fdf2d53a2f14ebaabbd7` |
| `doxygen-1.18.0-mac-intel.zip` | `8045d72f6f900fd430042339c1493d6eefcc85a7f990361fb57685682f16a2f9` |
| `doxygen-1.18.0.linux.bin.tar.gz` | `14fa81bdc34171edb5f1f02b1d60e74802f0439b77fa44e592565d517d72df90` |

```sh
test "$(python3.13 --version)" = "Python 3.13.18"
python3.13 -m venv /tmp/mlx-c-docs
/tmp/mlx-c-docs/bin/pip install --require-hashes --only-binary=:all: -r requirements.txt
test "$(doxygen --version | cut -d ' ' -f1)" = 1.18.0
doxygen Doxyfile
make html SPHINXBUILD=/tmp/mlx-c-docs/bin/sphinx-build
```
