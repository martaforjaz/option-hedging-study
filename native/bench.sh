#!/usr/bin/env bash
# Run from a scratch directory. All builds, audit dumps and timings stay there.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
 build)
    g++ -std=c++17 -O3 -march=native -fopenmp -fno-math-errno -ffp-contract=off -x c++ "$src/engine.cu" -o risk_cpu
    g++ -std=c++17 -O3 -march=native -fopenmp -ffast-math -x c++ "$src/engine.cu" -o bestcpu
    nvcc -std=c++17 -O3 -arch="${ARCH:-sm_120}" -lineinfo --ptxas-options=-v \
        -Xcompiler=-fopenmp,-O3,-march=native,-fno-math-errno "$src/engine.cu" -o risk_gpu
    ;;
 cpu)
    ./risk_cpu cpu fp64 10000 1 123 1 4 cpu.bin > cpu.jsonl
    ./bestcpu tiled fp64 10000 1 123 1 4 tiled.bin > tiled.jsonl
    for t in 8 16 20 24; do
        ./bestcpu tiled fp64 1000000 5 41000 1 "$t"
    done > cpu_tuning.jsonl
    ;;
 cpu-measure)
    workers=${THREADS:-20}
    for n in 100000 1000000 10000000; do
        repeats=21
        if [[ "$n" == 10000000 ]]; then repeats=5; fi
        for m in fp64 mixed fp32; do
            ./bestcpu tiled "$m" "$n" "$repeats" 50701 1 "$workers"
        done
    done > cpu_runs.jsonl
    ./risk_cpu cpu fp64 1000000 7 50701 1 "$workers" >> cpu_runs.jsonl
    ;;
 gpu)
    for m in fp64 mixed fp32 guarded compact; do
        ./risk_gpu gpu "$m" 10000 1 123 1 128 "$m.bin" > "$m.jsonl"
    done
    for anti in 0 1; do
        ./risk_gpu gpu fp64 100000 64 73300 "$anti" 128
    done > variance.jsonl
    for m in fp64 mixed fp32 guarded compact; do
        for b in 64 128 256 512; do
            ./risk_gpu gpu "$m" 1000000 7 41000 1 "$b"
        done
    done > gpu_tuning.jsonl
    ;;
 gpu-measure)
    for n in 100000 1000000 10000000 100000000; do
        repeats=21
        if [[ "$n" == 10000000 ]]; then repeats=5; fi
        if [[ "$n" == 100000000 ]]; then repeats=3; fi
        for m in fp64 mixed fp32 guarded compact; do
            case "$m" in
               fp64) block=${BLOCK_FP64:-128} ;;
               mixed) block=${BLOCK_MIXED:-256} ;;
               fp32) block=${BLOCK_FP32:-256} ;;
               compact) block=${BLOCK_COMPACT:-128} ;;
               guarded) block=${BLOCK_GUARDED:-128} ;;
            esac
            ./risk_gpu gpu "$m" "$n" "$repeats" 50701 1 "$block"
        done
    done > gpu_runs.jsonl
    ;;
 audit)
    # Datasets too large to commit. Never time these debug dumps.
    for m in fp64 mixed guarded compact fp32; do
        ./risk_gpu gpu "$m" 5000000 1 99041 1 128 "audit_$m.bin" > "audit_$m.jsonl"
    done
    ;;
 followup)
    # New seeds selected after the first 21-million-path payout audit.
    for m in fp64 mixed compact dual; do
        ./risk_gpu gpu "$m" 1000000 21 81571 1 128
    done > followup.jsonl
    ./risk_gpu gpu dual 100000000 3 50701 1 128 > dual_large.jsonl
    ;;
 profile)
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true \
        -o option_profile ./risk_gpu gpu mixed 1000000 5 41000 1 256
    nsys stats --report cuda_gpu_kern_sum --format csv option_profile.nsys-rep > trace.csv
    ;;
 *) echo "Usage: bash bench.sh build|cpu|cpu-measure|gpu|gpu-measure|audit|followup|profile" >&2; exit 2 ;;
esac
