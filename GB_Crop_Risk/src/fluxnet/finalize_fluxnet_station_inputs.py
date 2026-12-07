"""Wait for the bulk GEE download, retry failures, and assemble NetCDF products."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--wait-pid", type=int, required=True)
    p.add_argument("--project-root", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--processed", required=True)
    args = p.parse_args()
    root, raw = Path(args.project_root), Path(args.raw)
    while psutil.pid_exists(args.wait_pid):
        time.sleep(60)

    downloader = root / "src" / "download_fluxnet_station_inputs_gee.py"
    common = [sys.executable, str(downloader), "--metadata", args.metadata, "--output", str(raw),
              "--start-year", "2000", "--end-year", "2025", "--workers", "2"]
    for attempt in range(1, 4):
        summary = json.loads((raw / "download_summary.json").read_text(encoding="utf-8"))
        if int(summary.get("status_counts", {}).get("failed", 0)) == 0:
            break
        with (raw / f"retry_{attempt}.stdout.log").open("w", encoding="utf-8") as out, \
             (raw / f"retry_{attempt}.stderr.log").open("w", encoding="utf-8") as err:
            subprocess.run(common, stdout=out, stderr=err, check=False)

    assembler = root / "src" / "assemble_fluxnet_station_inputs.py"
    with (raw / "assemble.stdout.log").open("w", encoding="utf-8") as out, \
         (raw / "assemble.stderr.log").open("w", encoding="utf-8") as err:
        code = subprocess.run([
            sys.executable, str(assembler), "--input", str(raw), "--metadata", args.metadata,
            "--output", args.processed, "--start-year", "2000", "--end-year", "2025",
        ], stdout=out, stderr=err, check=False).returncode
    (raw / "pipeline_complete.json").write_text(json.dumps({"assembly_exit_code": code}), encoding="utf-8")


if __name__ == "__main__":
    main()
