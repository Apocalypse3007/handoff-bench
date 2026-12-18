"""Download the PhysioNet demo tables we use, verified against the official SHA256SUMS.txt.

physionet.org is often slow (a few KB/s), so files can also come from mirrors. Integrity does not
depend on the mirror: every file must match the checksum published on physionet.org, or it is
rejected and the next source is tried.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_SUM_LINE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_CHUNK = 1024 * 1024
USER_AGENT = "handoffbench-downloader/0.1"


class DownloadError(RuntimeError):
    pass


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse `sha256sum` output into {relative_path: lowercase_hex}."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _SUM_LINE.match(line)
        if not m:
            raise ValueError(f"malformed SHA256SUMS line: {raw!r}")
        out[m.group(2)] = m.group(1).lower()
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def is_verified(path: Path, expected: str) -> bool:
    return path.is_file() and file_sha256(path) == expected


def candidate_urls(official: str, mirrors: list[str], rel: str) -> list[str]:
    """Mirrors first (fast), official last. Order does not affect integrity."""
    return [m.rstrip("/") + "/" + rel for m in mirrors] + [official.rstrip("/") + "/" + rel]


def http_fetch(url: str, part: Path, timeout: float = 60.0, attempts: int = 4) -> None:
    """Download url into `part`, resuming with an HTTP Range request if `part` already has bytes."""
    last: Exception | None = None
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                # 206 = resumed; 200 = server ignored Range, so restart from scratch.
                mode = "ab" if (have and resp.status == 206) else "wb"
                with part.open(mode) as fh:
                    while chunk := resp.read(_CHUNK):
                        fh.write(chunk)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # range not satisfiable: already complete
                return
            last = e
        except OSError as e:
            last = e
        time.sleep(min(2**attempt, 15))
    raise DownloadError(f"{url}: {last}")


def fetch_verified(
    urls: list[str],
    dest: Path,
    expected_sha: str,
    fetch: Callable[[str, Path], None] = http_fetch,
) -> str:
    """Ensure `dest` exists with the expected hash. Returns 'cached' or the URL that succeeded."""
    if is_verified(dest, expected_sha):
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    errors: list[str] = []
    for url in urls:
        try:
            fetch(url, part)
        except Exception as e:  # noqa: BLE001 - any failure means: try the next source
            errors.append(f"{url}: {e}")
            continue
        if part.exists() and file_sha256(part) == expected_sha:
            part.replace(dest)
            return url
        errors.append(f"{url}: checksum mismatch")
        part.unlink(missing_ok=True)
    if dest.exists() and not is_verified(dest, expected_sha):
        dest.unlink()
    raise DownloadError(f"{dest.name}: all sources failed:\n  " + "\n  ".join(errors))


def fetch_text(url: str, timeout: float = 300.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def sums_url(spec: dict[str, Any]) -> str:
    """Checksums are trusted only from physionet.org, never from a mirror."""
    official = spec["official"]
    if not official.startswith("https://physionet.org/"):
        raise ValueError(f"official source must be https://physionet.org/..., got {official!r}")
    return official.rstrip("/") + "/SHA256SUMS.txt"


# ---- manifest -------------------------------------------------------------------------------

_manifest_lock = threading.Lock()


def read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"datasets": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("datasets", {})
    return data


def _write_manifest(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def record_manifest(path: Path, dataset: str, rel: str, *, sha256: str, source: str, size: int) -> None:
    """Record where a verified file came from. A later 'cached' hit keeps the original source."""
    with _manifest_lock:
        data = read_manifest(path)
        entries = data["datasets"].setdefault(dataset, {})
        prev = entries.get(rel)
        if source == "cached" and prev and prev.get("sha256") == sha256:
            source = prev["source"]
        entries[rel] = {
            "sha256": sha256,
            "size": size,
            "source": source,
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _write_manifest(path, data)


def record_sums_source(path: Path, dataset: str, url: str) -> None:
    with _manifest_lock:
        data = read_manifest(path)
        data.setdefault("sha256sums", {})[dataset] = url
        _write_manifest(path, data)


# ---- verification gate (used by `hb data build`) --------------------------------------------


def verify_required(raw_dir: Path, datasets: dict[str, Any], only: list[str] | None = None) -> list[str]:
    """Re-hash every required file against the official SHA256SUMS.txt. Returns a list of problems."""
    problems: list[str] = []
    for name, spec in datasets.items():
        if only is not None and name not in only:
            continue
        sums_path = raw_dir / name / "SHA256SUMS.txt"
        if not sums_path.is_file():
            problems.append(f"{name}: SHA256SUMS.txt missing (run `hb data download`)")
            continue
        sums = parse_sha256sums(sums_path.read_text(encoding="utf-8"))
        for rel in spec["files"]:
            path = raw_dir / name / rel
            if rel not in sums:
                problems.append(f"{name}/{rel}: not listed in official SHA256SUMS.txt")
            elif not path.is_file():
                problems.append(f"{name}/{rel}: missing")
            elif file_sha256(path) != sums[rel]:
                problems.append(f"{name}/{rel}: checksum mismatch")
    return problems


# ---- driver ---------------------------------------------------------------------------------


def download_dataset(
    name: str, spec: dict[str, Any], raw_dir: Path, manifest: Path, workers: int = 8
) -> tuple[dict[str, str], dict[str, str]]:
    """Download one dataset's listed files. Returns ({rel: source}, {rel: error})."""
    out_dir = raw_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    url = sums_url(spec)
    sums_path = out_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        text = fetch_text(url)
        parse_sha256sums(text)  # validate before saving
        sums_path.write_text(text, encoding="utf-8")
    record_sums_source(manifest, name, url)
    sums = parse_sha256sums(sums_path.read_text(encoding="utf-8"))

    not_listed = [f for f in spec["files"] if f not in sums]
    if not_listed:
        raise DownloadError(f"{name}: files not in official SHA256SUMS.txt: {not_listed}")

    done: dict[str, str] = {}
    failed: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                fetch_verified,
                candidate_urls(spec["official"], spec.get("mirrors") or [], rel),
                out_dir / rel,
                sums[rel],
            ): rel
            for rel in spec["files"]
        }
        for fut in as_completed(futures):
            rel = futures[fut]
            try:
                done[rel] = fut.result()
            except DownloadError as e:
                failed[rel] = str(e)
                log.error("%s/%s FAILED: %s", name, rel, e)
                continue
            path = out_dir / rel
            record_manifest(manifest, name, rel, sha256=sums[rel], source=done[rel], size=path.stat().st_size)
            log.info("%s/%s <- %s", name, rel, done[rel])
    return done, failed
