"""Print a run's log.jsonl as a table: python -m qmbl_dmrg.summary runs/<name> [...]"""

import json
import sys
from pathlib import Path


def main():
    for d in sys.argv[1:]:
        rows = [json.loads(line) for line in (Path(d) / "log.jsonl").read_text().splitlines() if line.strip()]
        if not rows:
            continue
        print(rows[0]["instance"])
        for r in rows:
            ex = r.get("minus_exact_per_site")
            ex = f"{ex:+.2e}" if ex is not None else "   n/a   "
            print(f"  chi {r['chi']:5d}  E/site {r['E_per_site']:.10f}  minus exact {ex}  "
                  f"trunc {r['max_trunc_err_last_sweep']:.1e}  sweeps {r['sweeps']:3d}  "
                  f"{r['seconds']:8.1f} s  peak {r['peak_rss_gb']:.2f} GB")


if __name__ == "__main__":
    main()
