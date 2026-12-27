#!/usr/bin/env python3
"""Download a reproducible subset of original MIT-Adobe FiveK DNGs.

Requires Python 3.9+; no additional packages required.
Default: download development split only (20 of the 520 planned images).
Use --split all to download all planned images.
"""
import argparse
import csv
import hashlib
import random
import re
import shutil
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit
from urllib.request import Request, urlopen

PAGE = "https://data.csail.mit.edu/graphics/fivek/"
SEED = 42
SPLITS = (("development", 20), ("calibration", 200), ("test", 300))
FIELDS = ("photo_id", "split", "source_filename", "url")
HOST = "data.csail.mit.edu"
TIFF_HEADERS = (b"II*\x00", b"MM\x00*")


class DNGLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = {}

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        href = dict(attrs).get("href")
        if not href:
            return
        url = urljoin(PAGE, href)
        parts = urlsplit(url)
        if parts.hostname != HOST:
            return
        name = unquote(parts.path.rsplit("/", 1)[-1])
        match = re.fullmatch(r"(a\d{4})-.*\.dng", name, re.I)
        if match and "/img/dng/" in parts.path.lower():
            photo_id = match.group(1).lower()
            url = parts._replace(scheme="https").geturl()
            item = {"photo_id": photo_id, "source_filename": name, "url": url}
            if photo_id in self.links and self.links[photo_id] != item:
                raise ValueError(f"Conflicting source URLs: {photo_id}")
            self.links[photo_id] = item


def request(url, timeout=90):
    from urllib.parse import quote

    parts = urlsplit(url)
    url = parts._replace(
        path=quote(parts.path, safe="/%")
    ).geturl()

    return urlopen(
        Request(url, headers={"User-Agent": "FiveK-research-subset/1.0"}),
        timeout=timeout
    )


def make_manifest(output):
    path = output / "manifest.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        verify_manifest(rows)
        print(f"Using existing manifest: {path}")
        return rows
    print("Reading links from the official FiveK page...", flush=True)
    with request(PAGE) as response:
        parser = DNGLinks()
        parser.feed(response.read().decode("utf-8", errors="replace"))
    if len(parser.links) != 5000:
        raise RuntimeError(f"Expected 5000 original DNG links; found {len(parser.links)}. Check the FiveK page.")
    ids = random.Random(SEED).sample(sorted(parser.links), sum(n for _, n in SPLITS))
    rows = []
    pos = 0
    for split, count in SPLITS:
        for photo_id in ids[pos:pos + count]:
            rows.append({**parser.links[photo_id], "split": split})
        pos += count
    verify_manifest(rows)
    temp = path.with_suffix(".csv.part")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print(f"Saved fixed 520-image manifest (seed={SEED}): {path}")
    return rows


def verify_manifest(rows):
    if len(rows) != sum(n for _, n in SPLITS):
        raise ValueError("Manifest must contain exactly 520 rows.")
    ids = [r["photo_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate photo IDs in manifest.")
    for split, count in SPLITS:
        if sum(r["split"] == split for r in rows) != count:
            raise ValueError(f"Unexpected size of split {split}.")
    for row in rows:
        if not re.fullmatch(r"a\d{4}", row["photo_id"]):
            raise ValueError("Invalid photo ID.")
        parts = urlsplit(row["url"])
        if parts.scheme != "https" or parts.hostname != HOST or not parts.path.lower().endswith(".dng"):
            raise ValueError("Unexpected source URL.")


def valid_file(path):
    if not path.is_file() or path.stat().st_size < 128:
        return False
    with path.open("rb") as f:
        return f.read(4) in TIFF_HEADERS


def sha256sum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(row, dest):
    if valid_file(dest):
        return "existing"
    temp = dest.with_suffix(".dng.part")
    for attempt in range(1, 4):
        try:
            with request(row["url"]) as response:
                length = response.headers.get("Content-Length")
                expected = int(length) if length and length.isdigit() else None
                if expected and shutil.disk_usage(dest.parent).free < expected + 100 * 1024**2:
                    raise OSError("Not enough disk space for safe download.")
                with temp.open("wb") as f:
                    shutil.copyfileobj(response, f, length=1024**2)
            if expected is not None and temp.stat().st_size != expected:
                raise IOError("Incomplete download (Content-Length mismatch).")
            if not valid_file(temp):
                raise IOError("Downloaded file does not look like TIFF/DNG.")
            temp.replace(dest)
            return "downloaded"
        except (OSError, ValueError) as exc:
            temp.unlink(missing_ok=True)
            print(f"  Attempt {attempt}/3 failed: {exc}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2 * attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=[s for s, _ in SPLITS] + ["all"], default="development")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "fivek_pilot")
    parser.add_argument("--manifest-only", action="store_true", help="Save the selection without downloading images.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = make_manifest(output)
    if args.manifest_only:
        return 0
    selected = [r for r in rows if args.split == "all" or r["split"] == args.split]
    free = shutil.disk_usage(output).free / 1024**3
    print(f"Selected {len(selected)} DNGs; available space: {free:.2f} GiB.")
    failed = []
    records = []
    for index, row in enumerate(selected, 1):
        folder = output / "raw" / row["split"]
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / (row["photo_id"] + ".dng")
        print(f"[{index}/{len(selected)}] {row['photo_id']} ({row['split']})", flush=True)
        if shutil.disk_usage(output).free < 100 * 1024**2 and not valid_file(dest):
            print("Stopping: less than 100 MiB free. Free space or change --output.")
            return 1
        try:
            status = download(row, dest)
            records.append({
                **row, "local_path": dest.relative_to(output).as_posix(),
                "bytes": dest.stat().st_size, "sha256": sha256sum(dest),
            })
            print(f"  {status}: {dest.stat().st_size / 1024**2:.2f} MiB", flush=True)
            if status == "downloaded":
                time.sleep(0.35)
        except (OSError, ValueError) as exc:
            failed.append((row["photo_id"], str(exc)))
    log = output / f"downloads_{args.split}.csv"
    with log.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + ("local_path", "bytes", "sha256"))
        writer.writeheader()
        writer.writerows(records)
    print(f"Finished: {len(records)}/{len(selected)}; metadata: {log}")
    for photo_id, error in failed:
        print(f"FAILED {photo_id}: {error}")
    print("Rerun the same command to retry missing files." if failed else "Done. Validate DNG decoding and review near-duplicate frames before analysis.")
    return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun the same command to continue.")
        sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
