import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
EXEC_DIR = ROOT / "exec"
COMMON_SOURCES = [
    "src/init_matrices.cpp",
    "src/cannons_matmul_shift.cpp",
]


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_program(name, compiler, sources, flags, skipped):
    output = EXEC_DIR / f"benchmark_{name}"
    command = [compiler, *flags, *sources, "-o", str(output)]
    print(f"Building {name}...", file=sys.stderr)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        message = (result.stdout + result.stderr).strip()
        skipped.append(
            {
                "implementation": name,
                "reason": f"compilation failed: {message}",
            }
        )
        print(f"Could not build {name}:\n{message}", file=sys.stderr)
        return None
    return output


def record_run(results, implementation, command, size, repetitions, timeout,
               processor_count=None, parameter=None):
    command = list(map(str, command))
    for repetition in range(1, repetitions + 1):
        started = time.perf_counter()
        try:
            result = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env={
                    **os.environ,
                    "OMPI_MCA_rmaps_base_oversubscribe": "1",
                } if processor_count else None,
            )
            elapsed = time.perf_counter() - started
            status = "ok" if result.returncode == 0 else "failed"
            error = None if status == "ok" else (
                result.stderr or result.stdout
            ).strip()
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started
            status = "timeout"
            error = f"exceeded {timeout} second timeout"
        except OSError as exc:
            elapsed = time.perf_counter() - started
            status = "failed"
            error = str(exc)

        results.append(
            {
                "implementation": implementation,
                "matrix_size": size,
                "processor_count": processor_count,
                "parameter": parameter,
                "repetition": repetition,
                "elapsed_seconds": round(elapsed, 6),
                "status": status,
                "error": error,
            }
        )
        print(
            f"{implementation} N={size}"
            f"{f' P={processor_count}' if processor_count else ''}"
            f"{f' {parameter}' if parameter else ''}: "
            f"{elapsed:.6f}s ({status})",
            file=sys.stderr,
        )
        if status != "ok":
            print(error, file=sys.stderr)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark available Cannon matrix multiplication implementations."
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=positive_int,
        default=[8, 16, 24, 32],
        help="matrix dimensions (default: 8 16 24 32)",
    )
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=3,
        help="runs per configuration (default: 3)",
    )
    parser.add_argument(
        "--block-sizes",
        nargs="+",
        type=positive_int,
        default=[64, 256],
        help="block sizes for the blocked threaded implementation",
    )
    parser.add_argument(
        "--mpi-process-counts",
        nargs="+",
        type=positive_int,
        default=[1, 4, 9],
        help="MPI process counts (must be perfect squares)",
    )
    parser.add_argument(
        "--cuda-tile-sizes",
        nargs="+",
        type=positive_int,
        default=[8, 16, 32],
        help="CUDA tile sizes to benchmark when nvcc is available",
    )
    parser.add_argument(
        "--timeout",
        type=positive_int,
        default=300,
        help="maximum seconds for each run (default: 300)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmark_results.csv",
        help="CSV output file (default: benchmark_results.csv)",
    )
    return parser.parse_args()


def save_results_csv(results, skipped, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "created_at_utc",
        "platform",
        "implementation",
        "matrix_size",
        "processor_count",
        "block_size",
        "tile_size",
        "repetition",
        "elapsed_seconds",
        "status",
        "error",
    ]
    created_at = datetime.now(timezone.utc).isoformat()
    system = platform.platform()
    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            parameter = result["parameter"] or {}
            writer.writerow(
                {
                    "created_at_utc": created_at,
                    "platform": system,
                    "implementation": result["implementation"],
                    "matrix_size": result["matrix_size"],
                    "processor_count": result["processor_count"],
                    "block_size": parameter.get("block_size"),
                    "tile_size": parameter.get("tile_size"),
                    "repetition": result["repetition"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "status": result["status"],
                    "error": result["error"],
                }
            )
        for item in skipped:
            writer.writerow(
                {
                    "created_at_utc": created_at,
                    "platform": system,
                    "implementation": item["implementation"],
                    "matrix_size": item.get("matrix_size"),
                    "processor_count": item.get("processor_count"),
                    "tile_size": item.get("tile_size"),
                    "status": "skipped",
                    "error": item["reason"],
                }
            )


def main():
    args = parse_args()
    EXEC_DIR.mkdir(exist_ok=True)
    results = []
    skipped = []
    executables = {}
    compile_failures = False

    cxx = shutil.which(os.environ.get("CXX", "g++"))
    if cxx:
        cxx_flags = ["-O3", "-std=c++17", "-Iinclude"]
        build_specs = [
            (
                "sequential",
                ["src/cannons_matmul_sequential.cpp", *COMMON_SOURCES],
                cxx_flags,
            ),
            (
                "threads_per_element",
                ["src/cannons_matmul_threads.cpp", *COMMON_SOURCES],
                [*cxx_flags, "-pthread"],
            ),
            (
                "threads_blocked",
                ["src/cannons_matmul_threads_opt.cpp", *COMMON_SOURCES],
                [*cxx_flags, "-pthread"],
            ),
        ]
        for name, sources, flags in build_specs:
            executable = build_program(name, cxx, sources, flags, skipped)
            if executable:
                executables[name] = executable
            else:
                compile_failures = True
    else:
        skipped.append(
            {"implementation": "C++", "reason": "g++ or $CXX is unavailable"}
        )
        compile_failures = True

    mpicxx = shutil.which("mpicxx")
    mpirun = shutil.which("mpirun")
    if mpicxx and mpirun:
        executable = build_program(
            "mpi",
            mpicxx,
            ["src/cannons_matmul_mpi.cpp", *COMMON_SOURCES],
            ["-O3", "-std=c++17", "-Iinclude"],
            skipped,
        )
        if executable:
            executables["mpi"] = executable
        else:
            compile_failures = True
    else:
        skipped.append(
            {
                "implementation": "mpi",
                "reason": "mpicxx and/or mpirun is unavailable",
            }
        )

    nvcc = shutil.which("nvcc")
    if nvcc:
        executable = build_program(
            "cuda",
            nvcc,
            [
                "src/main.cpp",
                "src/matrix.cpp",
                "src/cannon_shared.cu",
                "src/cannon_global.cu",
            ],
            ["-O3", "-std=c++17", "-Iinclude"],
            skipped,
        )
        if executable:
            executables["cuda"] = executable
        else:
            compile_failures = True
    else:
        skipped.append(
            {"implementation": "cuda_shared/cuda_global", "reason": "nvcc is unavailable"}
        )

    for size in args.sizes:
        for name in ["sequential", ""]:
            if name in executables:
                record_run(
                    results,
                    name,
                    [executables[name], size],
                    size,
                    args.repeats,
                    args.timeout,
                )

        if "threads_blocked" in executables:
            for block_size in args.block_sizes:
                record_run(
                    results,
                    "threads_blocked",
                    [executables["threads_blocked"], size, block_size],
                    size,
                    args.repeats,
                    args.timeout,
                    parameter={"block_size": block_size},
                )

        if "mpi" in executables:
            for process_count in args.mpi_process_counts:
                grid_size = math.isqrt(process_count)
                if grid_size * grid_size != process_count:
                    skipped.append(
                        {
                            "implementation": "mpi",
                            "matrix_size": size,
                            "processor_count": process_count,
                            "reason": "process count must be a perfect square",
                        }
                    )
                    continue
                if size % grid_size:
                    skipped.append(
                        {
                            "implementation": "mpi",
                            "matrix_size": size,
                            "processor_count": process_count,
                            "reason": f"matrix size must be divisible by {grid_size}",
                        }
                    )
                    continue
                record_run(
                    results,
                    "mpi",
                    [mpirun, "-np", process_count, executables["mpi"], size],
                    size,
                    args.repeats,
                    args.timeout,
                    processor_count=process_count,
                )

        if "cuda" in executables:
            for tile_size in args.cuda_tile_sizes:
                if tile_size not in (8, 16, 32):
                    skipped.append(
                        {
                            "implementation": "cuda",
                            "matrix_size": size,
                            "tile_size": tile_size,
                            "reason": "supported tile sizes are 8, 16, and 32",
                        }
                    )
                    continue
                for mode in ("shared", "global"):
                    record_run(
                        results,
                        f"cuda_{mode}",
                        [executables["cuda"], size, tile_size, mode],
                        size,
                        args.repeats,
                        args.timeout,
                        parameter={"tile_size": tile_size},
                    )

    output = args.output
    save_results_csv(results, skipped, output)
    print(
        f"Saved {len(results)} timing results and {len(skipped)} skipped "
        f"configurations to {output}",
        file=sys.stderr,
    )
    return int(compile_failures or any(row["status"] != "ok" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
