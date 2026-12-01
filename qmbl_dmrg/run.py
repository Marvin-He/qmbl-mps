"""Two-site DMRG on a QMBL instance, raising the bond dimension chi step by step.

    python -m qmbl_dmrg.run --instance J1J2/square_16_P_0.5 --chis 64,128,256 --threads 4 --out runs/x

For each chi it sweeps until the energy settles, then logs one line to <out>/log.jsonl (energy,
largest truncation error of the last sweep, sweeps, time, peak memory), saves the TeNPy state
(<out>/chi<chi>.tenpy.h5) and writes the verifier's file (<out>/chi<chi>.qmbl.h5).

Long runs: after every sweep it logs <out>/sweeps.jsonl and saves the state to <out>/current.tenpy.h5
with <out>/progress.json. SIGTERM asks it to stop at the end of the current sweep (exit code 3);
--resume continues from current.tenpy.h5 at the chi it stopped in. A hard kill loses at most the
sweep in progress.

Method: White, PRL 69, 2863 (1992); in MPS language Schollwöck, Ann. Phys. 326, 96 (2011), Sec. 6;
implementation TeNPy (Hauschild & Pollmann, SciPost Phys. Lect. Notes 5 (2018)), with its subspace
expansion mixer (Hubig et al., PRB 91, 155115 (2015)).
"""

from __future__ import annotations

import argparse
import os
import sys

EXIT_STOPPED = 3


def _set_threads(n: int) -> None:
    # Must run before numpy is imported: the BLAS libraries read these once (numpy here uses Accelerate).
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(n)


class StopRequested(Exception):
    pass


def load_state(path):
    """A saved MPS, brought into canonical form. A state saved between sweeps while the mixer is on can
    have a non-diagonal Schmidt matrix at one bond; DMRG then fails at once ("entropy with non-diagonal
    schmidt values", 2026-11-22). canonical_form() only changes the gauge: the energy stays the same."""
    from tenpy.tools import hdf5_io
    psi = hdf5_io.load(str(path))["psi"]
    psi.canonical_form()
    return psi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--chis", required=True, help="comma-separated bond dimensions, in order")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sweeps", type=int, default=30, help="per chi")
    ap.add_argument("--min-sweeps", type=int, default=4, help="per chi")
    ap.add_argument("--max-E-err", type=float, default=1e-10,
                    help="converged when the total energy (S units) changes less than this per sweep")
    ap.add_argument("--max-S-err", type=float, default=1e-6, help="and the entropy changes less than this")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/current.tenpy.h5 if present")
    ap.add_argument("--env-on-disk", metavar="DIR",
                    help="keep DMRG environments in DIR on disk instead of in RAM (TeNPy CacheFile, PickleStorage)")
    args = ap.parse_args(argv)
    _set_threads(args.threads)

    import json
    import resource
    import signal
    import time
    from pathlib import Path

    import tenpy
    from tenpy.algorithms import dmrg
    from tenpy.networks.mps import MPS
    from tenpy.tools import hdf5_io

    from .export import export
    from .models import build

    tenpy.tools.misc.setup_logging(to_stdout="WARNING")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chis = [int(c) for c in args.chis.split(",")]
    M, order, factor, init, info = build(args.instance)
    N = M.lat.N_sites
    div = info["per_site_divisor"]

    stop = {"requested": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(requested=True))

    def peak_gb():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS

    def save_atomic(obj, path: Path):
        tmp = path.with_suffix(".tmp.h5")
        hdf5_io.save(obj, str(tmp))
        os.replace(tmp, path)

    progress_file = out / "progress.json"
    progress = {"instance": args.instance, "chis": chis, "done": [], "current": None}
    psi = None
    if args.resume and progress_file.exists() and (out / "current.tenpy.h5").exists():
        old = json.loads(progress_file.read_text())
        if old["instance"] != args.instance:
            raise SystemExit(f"{out} holds {old['instance']}, not {args.instance}")
        progress["done"] = [c for c in old["done"] if c in chis]
        psi = load_state(out / "current.tenpy.h5")
        print(f"resuming: done {progress['done']}, state from chi {old['current']}", flush=True)
    if psi is None:
        psi = MPS.from_product_state(M.lat.mps_sites(), init, bc="finite")
    print(f"{args.instance}: N={N}, {info['n_bonds']} bonds, MPO bond dims max {max(M.H_MPO.chi)}, "
          f"threads {args.threads}", flush=True)

    t_all = time.time()
    for chi in chis:
        if chi in progress["done"]:
            continue
        progress["current"] = chi
        t0 = time.time()
        options = {
            "trunc_params": {"chi_max": chi, "svd_min": 1e-12},
            "mixer": True,
            "mixer_params": {"amplitude": 1e-5, "decay": 1.5, "disable_after": max(2, args.min_sweeps - 2)},
            "max_E_err": args.max_E_err,
            "max_S_err": args.max_S_err,
            "min_sweeps": args.min_sweeps,
            "max_sweeps": args.max_sweeps,
            "combine": True,
            "max_trunc_err": 1.0,   # TeNPy aborts above this; we log the truncation error ourselves
        }
        cache = None
        if args.env_on_disk:
            # Environments go to pickle files in a fresh temporary folder under DIR, deleted on close;
            # TeNPy keeps only the few it needs next in RAM (tenpy.tools.cache, Sweep._cache_optimize).
            from tenpy.tools.cache import CacheFile
            Path(args.env_on_disk).mkdir(parents=True, exist_ok=True)
            cache = CacheFile.open("PickleStorage", use_threading=False, delete=True, tmpdir=args.env_on_disk)
        eng = dmrg.TwoSiteDMRGEngine(psi, M, options, cache=cache)

        def between_sweeps(algorithm, chi=chi):
            # TeNPy emits this after each sweep but the last; psi is a complete MPS here.
            st = algorithm.sweep_stats
            row = {"chi": chi, "sweep": int(st["sweep"][-1]), "E_per_site": factor * float(st["E"][-1]) / div,
                   "max_trunc_err": float(st["max_trunc_err"][-1]), "max_chi": int(st["max_chi"][-1]),
                   "wall_s": round(time.time() - t0, 1), "peak_rss_gb": round(peak_gb(), 3),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with (out / "sweeps.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            save_atomic({"psi": algorithm.psi, "instance": args.instance, "chi": chi}, out / "current.tenpy.h5")
            progress_file.write_text(json.dumps(progress))
            if stop["requested"]:
                raise StopRequested

        eng.checkpoint.connect(between_sweeps)
        try:
            E, psi = eng.run()
        except StopRequested:
            print(f"stopped on request at chi {chi}; state saved in current.tenpy.h5", flush=True)
            return EXIT_STOPPED
        finally:
            if cache is not None:
                eng.env = None   # drop references into the cache before closing it
                cache.close()
        stats = eng.sweep_stats
        # Free the environments before the export, which holds every tensor densely at once
        # (100 sites at chi 2048: 6.7 GB). The energy below is computed one environment at a time.
        eng = None
        import gc
        gc.collect()
        E_mpo = M.H_MPO.expectation_value(psi)
        row = {
            "instance": args.instance, "chi": chi, "chi_reached": int(max(psi.chi)),
            "E_per_site": factor * E_mpo / div, "E_total_qmbl": factor * E_mpo,
            "minus_exact_per_site": (factor * E_mpo / div - info["exact_per_site"])
            if info["exact_per_site"] is not None else None,
            "E_dmrg_minus_mpo": float(E - E_mpo),
            "max_trunc_err_last_sweep": float(stats["max_trunc_err"][-1]),
            "sweeps": len(stats["sweep"]), "seconds": round(time.time() - t0, 1),
            "peak_rss_gb": round(peak_gb(), 3), "threads": args.threads,
            "resumed": bool(args.resume), "env_on_disk": bool(args.env_on_disk),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        hdf5_io.save({"psi": psi, "instance": args.instance, "chi": chi}, str(out / f"chi{chi}.tenpy.h5"))
        export(out / f"chi{chi}.qmbl.h5", psi, order, energy_total=factor * E_mpo, instance_id=args.instance,
               rotate_hadamard=info["rotate_hadamard"])
        with (out / "log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        progress["done"].append(chi)
        save_atomic({"psi": psi, "instance": args.instance, "chi": chi}, out / "current.tenpy.h5")
        progress_file.write_text(json.dumps(progress))
        print(json.dumps(row), flush=True)
        if stop["requested"]:
            print("stop requested; finished chi", chi, flush=True)
            return EXIT_STOPPED
    progress["current"] = None
    progress_file.write_text(json.dumps(progress))
    print(f"all chis done, {time.time() - t_all:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
