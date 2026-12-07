"""Generate the softmax (Table 3) or unsmoothed (Table 4) experiment from its seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

# Each worker solves many small systems. Limit nested BLAS parallelism.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

from design import DIMENSIONS, REGIMES, SOFT, TEMPS, make_inputs
from summarize import summarize


def save(path, rows):
    fields = list(rows[0])
    rows.sort(key=lambda row: tuple(row[k] for k in fields[:5]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        with target.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        target.replace(path)
    print(f"Wrote {len(rows)} rows to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=DIMENSIONS)
    parser.add_argument(
        "--quick", action="store_true", help="First matrix, unit rewards, two starts."
    )
    parser.add_argument(
        "--backend", choices=["auto", "native", "python"], default="auto", help="Euler backend."
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--outdir", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    dims = DIMENSIONS[args.study]
    if args.quick:
        games = make_inputs(dims[:1], nmat=1, nic=2)
        regimes = REGIMES[:1]
    else:
        games = make_inputs(dims)
        regimes = REGIMES
    if args.study == "softmax":
        from softmax import run_one

        jobs = [
            (game, regime, tau, i, SOFT)
            for game in games
            for regime in regimes
            for tau in TEMPS
            for i in range(len(game["initial_states"]))
        ]
        worker = run_one
        chunksize = 4
    else:
        from euler import choose_backend, run_batch

        backend = choose_backend(args.backend)
        print("Euler backend:", backend, flush=True)
        jobs = [(game, regime, backend) for game in games for regime in regimes]
        worker = run_batch
        chunksize = 1
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j, result in enumerate(pool.map(worker, jobs, chunksize=chunksize), 1):
            rows.extend([result] if args.study == "softmax" else result)
            if j % max(1, len(jobs) // 10) == 0:
                print(f"{j}/{len(jobs)} batches", flush=True)
    folder = args.outdir or Path("build") / ("quick" if args.quick else "full")
    path = folder / f"{args.study}.csv"
    save(path, rows)
    if not args.quick:
        summarize(path, args.study)


if __name__ == "__main__":
    main()
