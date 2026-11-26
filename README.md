# ANNLite

ANNLite is an SSD-backed approximate nearest-neighbor index. Its 4 KiB page hierarchy keeps a compact root and PQ codebook in memory, reads routing and candidate pages from SSD, and reranks candidates using the original vectors.

## Quick start

On Debian or Ubuntu, install the build tools:

    sudo apt install build-essential cmake python3-venv liburing-dev

Build the native engine and install the Python CLI with the index-building dependencies:

    cmake -S . -B build
    cmake --build build -j
    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[build]'
    python examples/quickstart.py

The quick start generates a small dataset, builds an index, chooses search parameters, and prints Recall@10 and resident index size. To use your own vectors:

    annlite build base.fbin base.idx
    annlite gt base.fbin query.fbin gt.ibin
    annlite info base.idx
    annlite search base.idx query.fbin --gt gt.ibin --probe 32 --leaf-probe 96 --rerank 60

Use one comma-separated probe width per routing level. Omit the flag for an index with no routing levels. The files contain two little-endian int32 values (row count and dimension), followed by row-major vectors. Use `.fbin` for float32 or `.u8bin` for uint8. See [search parameters](docs/search.md) and [device tuning](docs/tuning.md) for choosing widths.

## Documentation

- [Installation and build options](docs/install.md)
- [Index construction and input formats](docs/build.md)
- [CLI, Python, C++ and C search APIs](docs/search.md)
- [Device profiling and tuning](docs/tuning.md)
- [Insert, delete and compact](docs/update.md)
- [On-disk format](docs/format.md)
