"""Run every test in contlogic/tests.py and contlogic/tests_t5.py without pytest (the OSRL image has no pytest).
`python -m contlogic.selftest t5` runs the Table-5 tests only."""
import sys
import time
import traceback

from contlogic import tests, tests_t5


def main():
    mods = [tests_t5] if sys.argv[1:] == ["t5"] else [tests, tests_t5]
    names = [(m, n) for m in mods for n in dir(m) if n.startswith("test_")]
    failed = 0
    for mod, name in names:
        t0 = time.time()
        try:
            getattr(mod, name)()
            print(f"ok    {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {name}", flush=True)
            traceback.print_exc()
    print(f"{len(names) - failed}/{len(names)} passed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
