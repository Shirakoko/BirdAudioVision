"""Resumable download of the official SSW60 archive, with final MD5 verification."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

URL = "https://ml-inat-competition-datasets.s3.us-east-2.amazonaws.com/ssw60/ssw60.tar.gz"
ALIASES = (
    URL,
    "https://ml-inat-competition-datasets.s3.dualstack.us-east-2.amazonaws.com/ssw60/ssw60.tar.gz",
    "https://s3.us-east-2.amazonaws.com/ml-inat-competition-datasets/ssw60/ssw60.tar.gz",
)
TOTAL = 33357033105
MD5 = "af0a54ea1a897d130d91be8ffe0de81c"  # Official published transport checksum.
REQUEST_BYTES = 16 * 1024 * 1024


def chunk_stage(directory, start):
    return directory / f"{start}.part"


def get_chunk(url, start, end, size, directory):
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is required to fetch SSW60 ranges")
    part = chunk_stage(directory, start)
    incoming = part.with_suffix(".incoming")
    if part.is_symlink() or incoming.is_symlink():
        raise ValueError(f"Unsafe staged range paths for offset {start}")
    length = part.stat().st_size if part.exists() else 0
    if length > end - start + 1:
        raise ValueError(f"Staged SSW60 range is longer than expected: {part}")
    origins = ALIASES if url == URL else (url,)
    empty_retries = 0
    while start + length <= end:
        offset = start + length
        request_end = min(end, offset + REQUEST_BYTES - 1)
        request_length = request_end - offset + 1
        expected = f"206|bytes {offset}-{request_end}/{size}"
        origin = origins[(start // REQUEST_BYTES + empty_retries) % len(origins)]
        incoming.unlink(missing_ok=True)
        response = subprocess.run([
            curl, "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "15",
            "--max-time", "55", "--max-filesize", str(request_length),
            "--range", f"{offset}-{request_end}", "--output", os.fspath(incoming),
            "--write-out", "%{http_code}|%header{content-range}", origin,
        ], capture_output=True, check=False)
        header = response.stdout.decode("utf-8", errors="replace").strip()
        received = incoming.stat().st_size if incoming.exists() else 0
        if (header == expected and 0 < received <= request_length
                and response.returncode in (0, 18, 28, 56, 92)
                and (response.returncode != 0 or received == request_length)):
            # A timed-out HTTP 206 can still contain the requested prefix.
            # Retain it and ask for the next offset instead of restarting.
            with incoming.open("rb") as source, part.open("ab") as dest:
                shutil.copyfileobj(source, dest)
                dest.flush()
                os.fsync(dest.fileno())
            length += received
            empty_retries = 0
        else:
            empty_retries += 1
            if empty_retries == 8:
                detail = response.stderr.decode("utf-8", errors="replace").strip()
                incoming.unlink(missing_ok=True)
                raise ValueError(f"Could not fetch {expected}: curl {response.returncode}: {detail}")
            time.sleep(min(empty_retries, 4))
        incoming.unlink(missing_ok=True)
    return part.read_bytes()


def digest(path, algorithm):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def download(path: Path, workers: int, chunk_bytes: int, url=URL, size=TOTAL, md5=MD5):
    if path.exists():
        if path.stat().st_size == size and digest(path, "md5") == md5:
            print(f"Verified existing archive: {path}", flush=True)
            return
        raise ValueError(f"Existing destination is not the official archive: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    incomplete = path.with_name(path.name + ".ranges")
    state_file = incomplete.with_suffix(".ranges.json")
    staging = incomplete.with_suffix(".ranges.parts")
    if staging.is_symlink():
        raise ValueError(f"Unsafe range staging location: {staging}")
    staging.mkdir(exist_ok=True)
    identity = {"url": url, "size": size, "chunk": chunk_bytes, "md5": md5}
    chunks = (size + chunk_bytes - 1) // chunk_bytes
    if state_file.exists():
        state = json.loads(state_file.read_text(encoding="utf-8"))
        if (state["identity"] != identity or not incomplete.is_file()
                or incomplete.stat().st_size != size):
            raise ValueError("Resize/resume parameters do not match the partial download")
        done = set(state["done"])
        if not done.issubset(range(chunks)):
            raise ValueError("Invalid progress index in partial download")
    else:
        done = set()
        if incomplete.exists() and incomplete.stat().st_size != size:
            raise ValueError(f"Unexpected partial download size: {incomplete}")
        if not incomplete.exists():
            with incomplete.open("xb") as out:
                out.truncate(size)
    remaining = iter(i for i in range(chunks) if i not in done)
    persisted = set(done)
    print(f"SSW60: resuming at {len(done)}/{chunks} verified HTTP ranges", flush=True)

    def bounds(i):
        return i * chunk_bytes, min(size, (i + 1) * chunk_bytes) - 1

    def save_state(out):
        out.flush()
        os.fsync(out.fileno())
        draft = state_file.with_suffix(".json.tmp")
        draft.write_text(json.dumps({"identity": identity, "done": sorted(done)}), encoding="utf-8")
        draft.replace(state_file)
        for i in done - persisted:
            chunk_stage(staging, bounds(i)[0]).unlink(missing_ok=True)
        persisted.update(done)

    with incomplete.open("r+b") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}

        def request_one():
            i = next(remaining, None)
            if i is not None:
                start, end = bounds(i)
                pending[pool.submit(get_chunk, url, start, end, size, staging)] = i

        for _ in range(workers):
            request_one()
        try:
            while pending:
                ready = wait(pending, return_when=FIRST_COMPLETED).done
                for task in ready:
                    i = pending.pop(task)
                    data = task.result()
                    out.seek(bounds(i)[0])
                    out.write(data)
                    done.add(i)
                    if len(done) % 8 == 0 or len(done) == chunks:
                        save_state(out)
                        print(f"SSW60 ranges: {len(done)}/{chunks} ({len(done) / chunks:.1%})",
                              flush=True)
                    request_one()
        finally:
            save_state(out)
    if len(done) != chunks or digest(incomplete, "md5") != md5:
        raise ValueError("Official SSW60 MD5 did not match; archive not promoted")
    incomplete.replace(path)
    print(f"Verified official archive: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-mib", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 1 <= args.chunk_mib <= 128:
        parser.error("Use 1–12 workers and 1–128 MiB chunks")
    download(args.archive, args.workers, args.chunk_mib << 20)


if __name__ == "__main__":
    main()
