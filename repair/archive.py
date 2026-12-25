"""Lossless, bounded, run-local storage for closed native measurements."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .plan import M, require, sha

BLOCK = 256 * M
MAX_FILES = 2048
STORE = "raw-archives"
PROBE = r"models/probes/probe-[0-9a-f]{24}/attempt-[0-9a-f]{32}"
SESSION = r"models/probe-sessions/round-\d{2}-[0-9a-f]{12}"
SCHEDULE = r"jobs/schedule-[0-9a-f]{32}"
LAUNCH = PROBE + r"/round-\d{2}/launch-\d{3}"
HELPER = r"jobs/probe-\d{6}-[\w.-]+-[0-9a-f]{32}"
RAW = re.compile(
    rf"(?:{PROBE}/(?:sample-\d{{2}}-\d{{3}}|result)\.json"
    rf"|{SESSION}/(?:collected/[\w.-]+/)?native/j\d{{4,6}}\.w\d+\.jsonl"
    rf"|{HELPER}/stdout\.log"
    rf"|{SCHEDULE}/(?:collected/[\w.-]+/)?native/trace\.rank-\d+\.bin"
    rf"|{SCHEDULE}/incoming-payload\.json)"
)


def allowed(name):
    return RAW.fullmatch(name) and ".." not in Path(name).parts and str(Path(name)) == name


def fingerprint(path):
    s = path.lstat()
    require(path.is_file() and not path.is_symlink() and s.st_nlink == 1, f"unsafe raw file {path}")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def walk(root):
    """Ignore models, candidate XML, fit evidence, ownership and receipts."""
    for parent in ("models/probes", "models/probe-sessions", "jobs"):
        folder = root / parent
        require(folder.resolve() == folder, "symlink in run")
        if not folder.exists():
            continue

        def fail(error):
            raise error

        for base, dirs, files in os.walk(folder, onerror=fail):
            for name in dirs:
                path = Path(base) / name
                require(not path.is_symlink() and not path.is_mount(), f"unexpected directory {path}")
            for name in files:
                path = Path(base) / name
                rel = path.relative_to(root).as_posix()
                if allowed(rel):
                    stamp = fingerprint(path)
                    # Empty logs and tiny records do not warrant an archive.
                    if stamp[2] >= 4096:
                        yield rel, stamp


def chunks(items):
    group, size = {}, 0
    for name, stamp in items:
        if group and (size + stamp[2] > BLOCK or len(group) >= MAX_FILES):
            yield group
            group, size = {}, 0
        group[name] = stamp
        size += stamp[2]
    if group:
        yield group


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stream(source, out=None):
    digest = hashlib.sha256()
    while data := source.read(M):
        digest.update(data)
        if out is not None:
            out.write(data)
    return digest.hexdigest()


def checked_index(z, task):
    doc = json.loads(z.read("index.json"))
    index = doc["files"]
    names = z.namelist()
    require(
        doc["task_id"] == task
        and len(names) == len(index) + 1
        and set(names) == set(index) | {"index.json"}
        and all(allowed(n) for n in index),
        "archive identity or member mismatch",
    )
    return index


def verify(path, task, expected=None):
    with ZipFile(path) as z:
        index = checked_index(z, task)
        require(expected is None or expected == index, "archive index changed")
        for name, digest in index.items():
            with z.open(name) as src:
                require(stream(src) == digest, f"archive SHA-256 mismatch: {name}")
    return index


def write_chunk(root, task, group):
    folder = root / STORE
    folder.mkdir(mode=0o700, exist_ok=True)
    require(folder.resolve() == folder, "unsafe archive directory")
    size = sum(s[2] for s in group.values())
    require(shutil.disk_usage(folder).free > size + 512 * M, "not enough temporary archive space")
    index = {}
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as tmp:
        part = Path(tmp.name)
    try:
        with ZipFile(part, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for name, stamp in group.items():
                path = root / name
                require(path.resolve() == path and fingerprint(path) == stamp, "raw data changed")
                with path.open("rb") as source, z.open(name, "w", force_zip64=True) as target:
                    index[name] = stream(source, target)
            z.writestr("index.json", json.dumps(dict(task_id=task, files=index), sort_keys=True))
        if part.stat().st_size >= size:
            return 0, 0
        with part.open("rb") as f:
            os.fsync(f.fileno())
        verify(part, task, index)
        target = folder / (sha(part) + ".zip")
        # Atomic no-replace publication. No original is removed until every
        # member has round-tripped, and the archive and its directory are durable.
        os.link(part, target)
        sync_directory(folder)
        sync_directory(root)
        for name, stamp in group.items():
            path = root / name
            require(path.resolve() == path and fingerprint(path) == stamp, "raw data changed")
            path.unlink()
        return len(group), size - target.stat().st_size
    finally:
        part.unlink(missing_ok=True)


def restore(root, path, task):
    with ZipFile(path) as z:
        for name, digest in checked_index(z, task).items():
            dst = root / name
            require(dst.resolve() == dst and dst.parent.is_dir(), "unsafe restore target")
            if dst.exists():
                require(sha(dst) == digest, f"refusing to overwrite {name}")
                continue
            require(
                shutil.disk_usage(root).free > z.getinfo(name).file_size + 512 * M,
                "insufficient space for restoration",
            )
            with tempfile.NamedTemporaryFile(dir=dst.parent) as part:
                with z.open(name) as source:
                    require(stream(source, part) == digest, "restore checksum mismatch")
                part.flush()
                os.fsync(part.fileno())
                os.link(part.name, dst)


def archive(root, task, action):
    require(action in ("inspect", "pack", "verify", "restore"), "unknown archive operation")
    folder = root / STORE
    require(root.resolve() == root and folder.resolve() == folder, "unsafe archive location")
    covered = {}
    for path in sorted(folder.glob("*.zip")):
        require(path.is_file() and not path.is_symlink(), "unsafe archive")
        if action != "inspect":
            require(path.stem == sha(path), "corrupt archive")
            index = verify(path, task)
        else:
            with ZipFile(path) as z:
                index = checked_index(z, task)
        require(not covered.keys() & index.keys(), "duplicate archive members")
        covered.update(index)
        if action == "restore":
            restore(root, path, task)
    saved = moved = raw = 0
    if action in ("inspect", "pack"):
        for group in chunks(walk(root)):
            raw += sum(s[2] for s in group.values())
            if action != "pack":
                continue
            for name in group.keys() & covered.keys():
                path = root / name
                require(
                    sha(path) == covered[name] and fingerprint(path) == group[name],
                    "restored file changed",
                )
                saved += group.pop(name)[2]
                moved += 1
                path.unlink()
            if group:
                count, gain = write_chunk(root, task, group)
                saved += gain
                moved += count
    return dict(
        action=action,
        previous_members=len(covered),
        raw_bytes=raw,
        packed=moved,
        saved_bytes=saved,
        archive_bytes=sum(p.stat().st_size for p in folder.glob("*.zip")),
    )
