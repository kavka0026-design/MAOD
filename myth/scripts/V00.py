"""Create an isolated MAOD MYTH workspace and verify the historical input manifest."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

VERSION = "v2.0-candidate"
BRANCH = "dev/v2.0-candidate-myth"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve(strict=True)
    manifest = Path(__file__).with_name("inputs.json")
    pins = json.loads(manifest.read_text())
    if len(pins) != 78 or digest(manifest) != EXPECTED:
        raise ValueError("manifest changed")
    dirs = {}
    for kind, rel in dict(scripts="work/maod_v2_scoring_scripts", outputs="outputs/maod_v2_candidate",
                           logs="logs/maod_v2_candidate", audit="audit/maod_v2_candidate").items():
        folder = root / rel / "myth"
        if folder.resolve() != folder:
            raise ValueError("unexpected link " + rel)
        if not args.verify:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not folder.is_dir():
            raise ValueError(rel)
        dirs[kind] = str(folder)
    audit = Path(dirs["audit"])
    run = args.verify.resolve() if args.verify else Path(tempfile.mkdtemp(prefix="V00_", dir=audit))
    if run.parent != audit or not run.name.startswith("V00_"):
        raise ValueError("unexpected audit directory")
    print("Audit", run, flush=True)
    failed = []
    for key, expected in pins.items():
        try:
            if digest(root / key) != expected:
                failed.append([key, "changed"])
        except OSError as error:
            failed.append([key, type(error).__name__])
    report = dict(version=VERSION, branch=BRANCH, checked=len(pins), mismatches=failed,
                  status="REVIEW" if failed else "PASSED", directories=dirs,
                  script=digest(Path(__file__)), manifest=EXPECTED)
    file = run / "audit.json"
    if not args.verify:
        with file.open("x") as handle:
            json.dump(report, handle, indent=2)
    if json.loads(file.read_text()) != report:
        raise ValueError("verification mismatch")
    print("V00", "verification" if args.verify else "setup", report["status"], len(pins), len(failed))
    if failed:
        raise SystemExit(1)


EXPECTED = "3b19aac2e04217c55ecec02a8c7c8556d84d20f6d61c0f622b62b7a0bc7a668b"
if __name__ == "__main__":
    main()
