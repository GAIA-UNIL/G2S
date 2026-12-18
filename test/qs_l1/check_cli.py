"""Regression checks for the native QS binary, including both output maps."""
import argparse
from pathlib import Path
import secrets
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
import qs_benchmark as qb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, help="optional pre-refinement QS binary")
    args = parser.parse_args()
    qs = ROOT / "build/c++-build/qs"
    prefix = "refine_test_" + secrets.token_hex(6)
    qb.DATA_DIR.mkdir(parents=True, exist_ok=True)

    def run(flags, images=("a",), di="d", binary=qs, reject=False):
        job = str(100000000 + secrets.randbelow(900000000))
        names = [job, "id_" + job, "im_1_" + job, "im_2_" + job]
        if any(list(qb.DATA_DIR.glob(name + ".bgrid*")) for name in names):
            raise RuntimeError("job ID already in use")
        cmd = [binary, "-id", job, "-ti", *(prefix + t for t in images), "-di", prefix + di,
               "-k", "1.2", "-n", "10", "-s", "42", "-j", "1", *flags.split()]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=qs.parent)
            if reject:
                assert proc.returncode and "-l1refine requires" in proc.stderr + proc.stdout, flags
                return
            assert not proc.returncode, proc.stderr
            if "-l1refine adaptive" in flags:
                assert "L1 refinement: adaptive" in proc.stderr + proc.stdout
            maps = [qb.read_bgrid_payload(name) for name in names[2:]]
            assert all(maps), proc.stderr
            return maps
        finally:
            for name in names:
                for path in qb.DATA_DIR.glob(name + ".bgrid*"):
                    if path.is_symlink():
                        path.unlink()

    rng = np.random.default_rng(42)
    try:
        for name, shape in [("a", (33, 37)), ("b", (32, 36)), ("c", (12, 12, 12)), ("d", (16, 17)),
                            ("e", (10, 10, 10)), ("f", (7, 7)), ("g", (22, 20))]:
            x = rng.integers(0, 40, size=shape).astype(np.float32)
            if name in ("d", "e"):
                x[x < 38] = np.nan
            if name == "f":
                x[0, 0] = -1
            if name == "g":
                x[1, 2] = np.nan
            qb.write_bgrid(prefix + name, x, qb.CONTINUOUS)
        for base in ("", "-cn 1", "-cn 1 -l1w fourier"):
            default = run(base)
            assert default == run(base + " -l1refine off")
            if args.baseline:
                assert default == run(base, binary=args.baseline.resolve())
        for images, di, extra in [("a", "d", ""), ("ab", "d", "-l1w fourier -l1k 1 -l1r 4:35"),
                                  ("ab", "d", "-nV"), ("c", "e", "-l1k 2")]:
            base = "-cn 1 " + extra + " -l1refine "
            assert run(base + "adaptive", images, di) == run(base + "1000000", images, di)
        for flags in ("-l1refine 0", "-l1refine -1", "-l1refine 2.5", "-l1refine adaptive",
                      "-cn 1 -l1refine 8 -cti", "-cn 1 -l1refine 8 -ki " + prefix + "f",
                      "-cn 1 -l1refine 8 -l1refine 9"):
            run(flags, reject=True)
        run("-cn 1 -l1refine adaptive", images=("g",), reject=True)
        print("QS refinement CLI checks passed")
    finally:
        for path in qb.DATA_DIR.glob(prefix + "*.bgrid"):
            path.unlink()


if __name__ == "__main__":
    main()
