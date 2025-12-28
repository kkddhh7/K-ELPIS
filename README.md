# K-ELPIS

K-ELPIS is a C++ project for building and querying an index over float32 vectors, with optional
sharding via K-means.

K-ELPIS는 float32 벡터에 대한 인덱스를 구축하고 질의하는 C++ 프로젝트이며, K-means 기반
샤딩을 지원합니다.

## Overview / 개요

EN:
- Build a leaf-based index and run top-K queries on float32 vectors.
- Optional sharded layout using K-means clustering (K shards).
- Query output includes `PRED` lines for downstream evaluation.

KR:
- float32 벡터에 대한 leaf 기반 인덱스를 구축하고 top-K 질의를 수행합니다.
- K-means 클러스터링 기반 샤딩(K개 shard)을 선택적으로 지원합니다.
- 질의 출력에는 평가용 `PRED` 라인이 포함됩니다.

## Requirements / 요구 사항

EN:
- CMake >= 3.5
- C++ compiler with C++14 support
- Boost (chrono, timer, system, program_options)
- Optional: OpenMP-capable toolchain (project uses `-fopenmp` by default)

KR:
- CMake 3.5 이상
- C++14 지원 컴파일러
- Boost (chrono, timer, system, program_options)
- 선택 사항: OpenMP 지원 컴파일러(프로젝트가 기본적으로 `-fopenmp` 사용)

## Build / 빌드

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

EN:
- If CMake cannot find Boost, set `CMAKE_PREFIX_PATH` or `Boost_DIR`.

KR:
- CMake가 Boost를 찾지 못하면 `CMAKE_PREFIX_PATH` 또는 `Boost_DIR`를 설정하세요.

## Data Formats / 데이터 형식

EN:
- `base.bin`: float32, row-major, shape = (N, D)
- `queries.bin`: float32, row-major, shape = (Q, D)
- `gt_ids.u32`: uint32, shape = (Q, K), 0-based ids
- `gt_dk2.f32`: float32, shape = (Q,), squared distance threshold for tie-tolerant recall

KR:
- `base.bin`: float32, row-major, 크기 = (N, D)
- `queries.bin`: float32, row-major, 크기 = (Q, D)
- `gt_ids.u32`: uint32, 크기 = (Q, K), 0-based id
- `gt_dk2.f32`: float32, 크기 = (Q,), tie-tolerant recall용 제곱거리 임계값

## CLI Usage / CLI 사용법

EN:
- Build index: `--mode 0`
- Query index: `--mode 1`
- Key flags:
  - `--dataset`, `--dataset-size`, `--timeseries-size`
  - `--leaf-size`
  - `--kmeans-k` (1 for non-sharded, >1 for sharded)
  - `--kb` (HNSW M), `--Lb` (efConstruction), `--L` (search ef)
  - `--nprobes` (number of leaves to probe)

KR:
- 인덱스 구축: `--mode 0`
- 인덱스 질의: `--mode 1`
- 주요 옵션:
  - `--dataset`, `--dataset-size`, `--timeseries-size`
  - `--leaf-size`
  - `--kmeans-k` (1이면 비샤딩, 2 이상이면 샤딩)
  - `--kb` (HNSW M), `--Lb` (efConstruction), `--L` (검색 ef)
  - `--nprobes` (탐색할 leaf 개수)

## Run Examples / 실행 예시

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

EN:
- Query output contains `PRED` lines that list predicted IDs.

KR:
- 질의 출력에는 예측 ID를 나열하는 `PRED` 라인이 포함됩니다.

## Quick Run (build -> query -> eval) / 빠른 실행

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

EN:
- If `--dataset-size` or `--queries-size` is omitted, the script infers them from file size.
- Outputs:
  - `pred_*.log`: prediction log with `PRED` lines and a `[WALL]` line
  - `time_*.txt`: raw `/usr/bin/time` output
  - `summary.csv`: one CSV row per run

KR:
- `--dataset-size`, `--queries-size`를 생략하면 파일 크기에서 자동 추정합니다.
- 출력:
  - `pred_*.log`: `PRED` 라인과 `[WALL]` 라인이 포함된 로그
  - `time_*.txt`: `/usr/bin/time` 원본 출력
  - `summary.csv`: 실행당 한 줄씩 추가되는 CSV

## Index Layout / 인덱스 구조

EN (non-sharded):
- `index_dir/` contains `root.idx`, `leaf_of_point.mmap`, `idmap.u32`, and related files.

EN (sharded):
- `index_dir/` contains `shards.meta`, `kmeans_centroids.bin`, and shard folders `s0/`, `s1/`, ...
- Each shard folder contains `idmap.u32`, per-shard index files, and optional `leaf_of_point.mmap`.

KR (비샤딩):
- `index_dir/`에 `root.idx`, `leaf_of_point.mmap`, `idmap.u32` 등이 생성됩니다.

KR (샤딩):
- `index_dir/`에 `shards.meta`, `kmeans_centroids.bin`, `s0/`, `s1/`... 디렉토리가 생성됩니다.
- 각 shard 폴더에는 `idmap.u32`, shard 인덱스 파일, (옵션) `leaf_of_point.mmap`이 포함됩니다.

## Repo Structure / 저장소 구조

EN:
- `code/` - C++ sources and CMake build files
- `code/include/` - public headers
- `code/src/` - implementation
- `scripts/` - helper scripts (evaluation, pipelines)

KR:
- `code/` - C++ 소스 및 CMake 빌드 파일
- `code/include/` - 공개 헤더
- `code/src/` - 구현부
- `scripts/` - 보조 스크립트(평가, 파이프라인)

## Generated Artifacts (not tracked) / Git 제외 대상

EN:
- `outputs/`
- `code/build/`, `code/build-*`
- `code/Release/`

KR:
- `outputs/`
- `code/build/`, `code/build-*`
- `code/Release/`

## Troubleshooting / 문제 해결

EN:
- Boost not found: install Boost and set `CMAKE_PREFIX_PATH` or `Boost_DIR`.
- OpenMP flag errors: the project passes `-fopenmp` by default; use a toolchain
  that supports OpenMP.
- x86 SIMD flags: the project enables `-mavx`, `-mavx2`, and `-msse3`; use an x86_64
  toolchain or adjust flags if your compiler does not support them.
- Eval errors: `scripts/eval_recall_cli.py` expects `PRED` lines in the query log.

KR:
- Boost 찾기 실패: Boost 설치 후 `CMAKE_PREFIX_PATH` 또는 `Boost_DIR`를 설정하세요.
- OpenMP 오류: 프로젝트가 기본으로 `-fopenmp`를 사용하므로 OpenMP 지원 컴파일러가 필요합니다.
- x86 SIMD 옵션: `-mavx`, `-mavx2`, `-msse3`가 활성화되어 있으므로 x86_64 툴체인 또는
  호환 옵션이 필요합니다.
- 평가 오류: `scripts/eval_recall_cli.py`는 질의 로그의 `PRED` 라인을 필요로 합니다.
