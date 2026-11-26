# Install

ANNLite has two parts: a C++17 engine (library plus tools) and a Python package. The engine needs a compiler and CMake. The Python package needs `numpy`, and `faiss-cpu` only to build indexes.

## Platforms

- Linux supports the pread thread pool and optional io_uring.
- macOS uses the pread thread pool with uncached file reads.
- On Windows, use a Linux environment such as WSL2.

Indexes are plain files and do not depend on the machine: build on a workstation, copy the directory to the device.

## Dependencies

Linux (Debian/Ubuntu):

```bash
sudo apt install build-essential cmake python3 python3-venv liburing-dev   # liburing-dev is optional
```

The io_uring backend requires a Linux kernel with io_uring support and liburing development headers. Without it the engine uses the pread backend, which also works on older kernels. Kernel 6.1 or newer lets the io_uring backend use deferred completion; older kernels fall back to a plain ring automatically.

macOS:

```bash
xcode-select --install
brew install cmake python
```

Python packages:

```bash
pip install numpy               # search, profile, tune
pip install faiss-cpu           # build, ground truth
```

Wheels of `faiss-cpu` exist for x86-64 and aarch64 Linux and for macOS. On a small device, build the index elsewhere and install only `numpy` there.

## Compile

```bash
cmake -S . -B build
cmake --build build -j
```

This produces `build/libannlite.so` (`.dylib` on macOS), `build/annlite_bench`, `build/annlite_iobench` and `build/annlite_update`. Options:

| Option | Default | Effect |
|---|---|---|
| `-DANNLITE_NATIVE=OFF` | ON | Do not use `-march=native`; for binaries that run on other machines |
| `-DANNLITE_URING=OFF` | ON | Do not use io_uring even if liburing is installed |

The compiler needs AVX2 for the fastest distance kernels on x86-64 (`-march=native` enables it); other CPUs use portable loops that the compiler vectorizes.

## Python package

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[build]'
export ANNLITE_BIN="$PWD/build"
```

Use `pip install -e .` for search-only installs. Set `ANNLITE_BIN` to the directory containing the native tools and shared library when using an out-of-tree build.

To install the native tools under a separate prefix, run `cmake --install build --prefix /path/to/prefix` and set `ANNLITE_BIN=/path/to/prefix/bin`.

## Check

```bash
python -m unittest discover -s tests -v
```

The tests exercise index construction, search, device profiling, tuning and updates on generated data.

## Direct I/O and limits

- The engine opens index files with `O_DIRECT` so that reads reach the device. File systems that refuse it (tmpfs, some network file systems) fall back to buffered reads and `annlite search` reports `direct_io: false`; use a real disk for latency measurements.
- io_uring registers each searcher's read buffers with the kernel. If `ulimit -l` is too small the registration fails and plain reads are used. Raise the limit (`ulimit -l unlimited`, or `LimitMEMLOCK` in a systemd unit) for the best latency.
- `io_mode 2` (kernel submission polling) needs Linux 5.11 or newer, or root on older kernels.
