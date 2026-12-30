# MLX C API documentation sources

This directory contains the Doxygen configuration and supporting files for the
vendored MLX C API reference. It is not the oi-kit-inference user guide and is not built
as part of a normal Cargo build.

Rust users should consult `oi-kit-inference` Rustdoc and the [oi-kit-inference documentation
index](https://github.com/aaif-goose/oi-kit-inference/blob/main/doc/README.md). Backend implementers working directly with
MLX may also need the `safemlx` Rustdoc. The rendered upstream C reference is
available from the [MLX C documentation](https://ml-explore.github.io/mlx-c/).

Build the HTML reference from this directory with Doxygen 1.19.0 and Python
3.15.3. Verify the archive for your platform before placing `doxygen` on
`PATH`. [Doxygen 1.19.0 release](https://github.com/doxygen/doxygen/releases/tag/Release_1_19_0)

| Doxygen archive | SHA-256 |
| --- | --- |
| `doxygen-1.19.0-mac-arm.zip` | `64c095b762646fdb172d7800cb30a42af54a7de1ef4e6cd517175773b4aa0c91` |
| `doxygen-1.19.0-mac-intel.zip` | `91e80ef8d32ce4adae06c8df42ae44647b5a5080b2830068b42e6a714bf376aa` |
| `doxygen-1.19.0.linux.bin.tar.gz` | `81b3d53e3bf0d99c809b027f12778bfd5f969d30a2a474d1c1c7e38a33e7eef9` |

```sh
test "$(python3.15 --version)" = "Python 3.15.3"
python3.15 -m venv /tmp/mlx-c-docs
/tmp/mlx-c-docs/bin/pip install --require-hashes --only-binary=:all: -r requirements.txt
test "$(doxygen --version | cut -d ' ' -f1)" = 1.19.0
doxygen Doxyfile
make html SPHINXBUILD=/tmp/mlx-c-docs/bin/sphinx-build
```
