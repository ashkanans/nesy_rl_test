"""Download DSRL datasets from DSRL's official URLs (dsrl/infos.py) and verify them against docs/dsrl_SHA256SUMS.

  python -m contlogic.t5_fetch --dir /data/dsrl --set bullet          # the 8 Bullet files (925 MB)
  python -m contlogic.t5_fetch --dir /data/dsrl --set all             # all 38 (25.9 GB)
  python -m contlogic.t5_fetch --dir /data/dsrl --set bullet --verify_only

Files land flat in --dir under DSRL's own names (what DSRL_DATASET_DIR expects). A partial file is resumed with an HTTP
Range request; a finished file is checked by size and SHA-256 (the sums were computed on the laptop's verified copies,
docs/dsrl_SHA256SUMS). Exit code 1 if any file is missing or wrong after the run.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

SUMS = Path(__file__).resolve().parent / "docs" / "dsrl_SHA256SUMS"
BULLET = ["BallCircle", "CarCircle", "AntCircle", "DroneCircle", "BallRun", "CarRun", "AntRun", "DroneRun"]


def sha256(path: Path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def download(url: str, dest: Path, tries=5):
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "contlogic-fetch", **({"Range": f"bytes={have}-"}
                                                                                    if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:           # the server ignored the Range: start again
                    f.truncate(0)
                total = have + int(r.headers.get("Content-Length", 0))
                t0, last = time.time(), 0.0
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
                    if time.time() - last > 30:
                        last = time.time()
                        print(f"  {dest.name}: {f.tell() / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
            os.replace(part, dest)
            return
        except OSError as e:
            print(f"  {dest.name}: attempt {attempt} failed ({e}); retrying", flush=True)
            time.sleep(min(60, 5 * attempt))
    raise SystemExit(f"could not download {url}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=os.environ.get("DSRL_DATASET_DIR", "/data/dsrl"))
    p.add_argument("--set", choices=["bullet", "all"], default="bullet")
    p.add_argument("--tasks", default=None, help="comma-separated dataset names instead of --set")
    p.add_argument("--verify_only", action="store_true")
    args = p.parse_args(argv)
    import dsrl.infos as infos      # DSRL's URLs (git 71064f2)

    sums = {}
    for line in SUMS.read_text().splitlines():
        if line.strip():
            h, name = line.split()
            sums[name] = h
    tasks = args.tasks.split(",") if args.tasks else (BULLET if args.set == "bullet" else list(infos.DATASET_URLS))
    root = Path(args.dir)
    root.mkdir(parents=True, exist_ok=True)
    bad = []
    for t in tasks:
        url = infos.DATASET_URLS[t]
        name = os.path.basename(url)
        dest = root / name
        if not dest.exists() and not args.verify_only:
            print(f"download {t}: {url}", flush=True)
            download(url, dest)
        if not dest.exists():
            print(f"MISSING {name}")
            bad.append(name)
            continue
        want = sums.get(name)
        got = sha256(dest)
        ok = want is not None and got == want
        print(f"{'ok      ' if ok else 'MISMATCH'} {name} ({dest.stat().st_size / 1e6:.0f} MB)", flush=True)
        if not ok:
            bad.append(name)
    if bad:
        print(f"{len(bad)} of {len(tasks)} files missing or wrong: {bad}")
        sys.exit(1)
    print(f"all {len(tasks)} files present and verified in {root}")


if __name__ == "__main__":
    main()
