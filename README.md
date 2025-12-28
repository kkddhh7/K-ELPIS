# K-ELPIS

K-ELPIS is a C++ project for building and querying an index over float32 vectors,
with optional sharding via K-means.

## Build

Release:

```sh
cmake -S code -B code/build -DCMAKE_BUILD_TYPE=Release
cmake --build code/build -j
```

Debug:

```sh
cmake -S code -B code/build -DCMAKE_BUILD_TYPE=Debug
cmake --build code/build -j
```

## Run Examples

Build (non-sharded):

```sh
code/build/ELPIS --mode 0 \
  --dataset /path/to/base.bin \
  --dataset-size 1000000 \
  --timeseries-size 96 \
  --leaf-size 100 \
  --kmeans-k 1 \
  --kb 16 \
  --Lb 200 \
  --index-path /path/to/index_dir
```

Query:

```sh
code/build/ELPIS --mode 1 \
  --queries /path/to/queries.bin \
  --queries-size 10000 \
  --timeseries-size 96 \
  --k 10 \
  --L 200 \
  --nprobes 10 \
  --index-path /path/to/index_dir
```

## Quick Run (build -> query -> eval)

Use the end-to-end pipeline script (build, query, eval):

```sh
scripts/run_pipeline.sh \
  --base /path/to/base.bin \
  --queries /path/to/queries.bin \
  --gt-ids /path/to/gt_ids.u32 \
  --gt-dk2 /path/to/gt_dk2.f32 \
  --dim 96 \
  --k 10 \
  --out-dir /path/to/out \
  --index-dir /path/to/index_dir \
  --leaf-size 100 \
  --kmeans-k 1 \
  --M 16 \
  --efC 200 \
  --ef 200 \
  --nprobes 10
```

## Repo Structure

- `code/` - C++ sources and CMake build files
- `code/include/` - public headers
- `code/src/` - implementation
- `scripts/` - helper scripts (evaluation, pipelines)

## Generated Artifacts (not tracked)

Typical generated outputs are not tracked in git, including:

- `outputs/`
- `code/build/`, `code/build-*`
- `code/Release/`

## Troubleshooting

- Boost not found: install Boost and set `CMAKE_PREFIX_PATH` or `Boost_DIR`.
- OpenMP flag errors: the project passes `-fopenmp` by default; use a toolchain
  that supports OpenMP.
- x86 SIMD flags: the project enables `-mavx`, `-mavx2`, and `-msse3`; use an
  x86_64 toolchain or adjust flags if your compiler does not support them.
