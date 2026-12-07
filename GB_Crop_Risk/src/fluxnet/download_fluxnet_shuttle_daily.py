from __future__ import annotations

import argparse
import io
import json
import logging
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import pandas as pd
import requests


class StrictHttpRangeReader(io.RawIOBase):
    """Seekable remote reader that refuses to fall back to full-file downloads."""

    def __init__(self, url: str, timeout: int = 120):
        self.url = url
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "FLUXNET-DD-range-extractor/1.0"})
        # A one-byte GET is intentional: ICOS sets its licence cookie only on GET,
        # while HEAD follows the redirect without that cookie and returns 404.
        response = self.session.get(
            url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=timeout
        )
        response.raise_for_status()
        content_range = response.headers.get("content-range", "")
        if response.status_code != 206 or "/" not in content_range:
            raise IOError(f"Server did not provide a ranged size probe: status={response.status_code}")
        self.size = int(content_range.rsplit("/", 1)[1])
        self.pos = 0
        self.bytes_received = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self.pos = new_pos
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.pos + size - 1)
        if end < self.pos:
            return b""

        response = self.session.get(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end}"},
            allow_redirects=True,
            timeout=self.timeout,
        )
        response.raise_for_status()
        if response.status_code != 206 or "content-range" not in response.headers:
            raise IOError(
                f"Server did not honor byte range {self.pos}-{end}; "
                f"status={response.status_code}"
            )
        data = response.content
        expected = end - self.pos + 1
        if len(data) != expected:
            raise IOError(f"Short range read: expected {expected}, received {len(data)}")
        self.pos += len(data)
        self.bytes_received += len(data)
        return data

    def close(self) -> None:
        self.session.close()
        super().close()


def safe_hub_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value.strip())


def valid_existing_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with path.open("rb") as handle:
            header = handle.readline(4096)
        return b"TIMESTAMP" in header and b"NEE" in header
    except OSError:
        return False


def extract_one(row: dict, output_root: Path, retries: int = 4) -> dict:
    site_id = str(row["site_id"])
    hub = safe_hub_name(str(row["data_hub"]))
    url = str(row["download_link"])
    hub_dir = output_root / hub
    hub_dir.mkdir(parents=True, exist_ok=True)

    last_error = None
    for attempt in range(1, retries + 1):
        reader = None
        part_path = None
        try:
            reader = StrictHttpRangeReader(url)
            with zipfile.ZipFile(reader) as archive:
                candidates = [
                    info for info in archive.infolist()
                    if "_FLUXMET_DD_" in Path(info.filename).name
                    and info.filename.lower().endswith(".csv")
                ]
                if len(candidates) != 1:
                    raise RuntimeError(
                        f"Expected one FLUXMET_DD CSV, found {len(candidates)}: "
                        f"{[x.filename for x in candidates]}"
                    )
                info = candidates[0]
                destination = hub_dir / Path(info.filename).name
                if valid_existing_csv(destination) and destination.stat().st_size == info.file_size:
                    return {
                        "status": "skipped",
                        "site_id": site_id,
                        "hub": hub,
                        "file": str(destination),
                        "bytes": destination.stat().st_size,
                        "range_bytes": reader.bytes_received,
                    }

                part_path = destination.with_suffix(destination.suffix + ".part")
                with archive.open(info) as source, part_path.open("wb") as target:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        target.write(chunk)
                if part_path.stat().st_size != info.file_size:
                    raise IOError(
                        f"Extracted size mismatch: {part_path.stat().st_size} != {info.file_size}"
                    )
                if not valid_existing_csv(part_path):
                    raise IOError("Extracted CSV failed header validation")
                os.replace(part_path, destination)
                return {
                    "status": "downloaded",
                    "site_id": site_id,
                    "hub": hub,
                    "file": str(destination),
                    "bytes": destination.stat().st_size,
                    "range_bytes": reader.bytes_received,
                }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if part_path and part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            if attempt < retries:
                time.sleep(min(30, 2 ** attempt))
        finally:
            if reader is not None:
                reader.close()

    return {
        "status": "failed",
        "site_id": site_id,
        "hub": hub,
        "file": "",
        "bytes": 0,
        "range_bytes": 0,
        "error": last_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    snapshot = Path(args.snapshot)
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    log_path = output_root / "download_fluxmet_dd.log"
    event_path = output_root / "download_events.jsonl"
    summary_path = output_root / "download_summary.json"
    manifest_path = output_root / "download_manifest.csv"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
    )

    catalog = pd.read_csv(snapshot)
    required = {"data_hub", "site_id", "download_link", "fluxnet_product_name"}
    missing = required - set(catalog.columns)
    if missing:
        raise ValueError(f"Snapshot missing required columns: {sorted(missing)}")
    catalog = catalog.dropna(subset=["data_hub", "site_id", "download_link"])
    catalog = catalog.drop_duplicates("site_id").reset_index(drop=True)
    catalog.to_csv(output_root / "catalog_snapshot_used.csv", index=False)

    lock = Lock()
    results = []
    started = time.time()
    logging.info("Starting FLUXMET_DD range extraction for %d sites", len(catalog))

    with event_path.open("a", encoding="utf-8") as event_file:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(extract_one, row._asdict(), output_root): row.site_id
                for row in catalog.itertuples(index=False)
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                with lock:
                    results.append(result)
                    event_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    event_file.flush()
                logging.info(
                    "[%d/%d] %s %s %s",
                    completed, len(futures), result["status"], result["hub"], result["site_id"],
                )

    frame = pd.DataFrame(results).sort_values(["status", "hub", "site_id"])
    frame.to_csv(manifest_path, index=False)
    counts = frame["status"].value_counts().to_dict()
    summary = {
        "snapshot": str(snapshot),
        "site_count": len(catalog),
        "status_counts": counts,
        "output_csv_bytes": int(frame["bytes"].sum()),
        "http_range_bytes": int(frame["range_bytes"].sum()),
        "elapsed_seconds": round(time.time() - started, 2),
        "workers": args.workers,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logging.info("Finished: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
