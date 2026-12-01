import sys, os, time, shutil, urllib.request
from concurrent.futures import ThreadPoolExecutor


def fetch(url, out, conn=64):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int(r.headers["Content-Length"])
    print(f"[fetch] {url} -> {out} ({size//1048576} MiB, {conn} conns)", flush=True)

    partdir = out + ".parts"
    os.makedirs(partdir, exist_ok=True)
    seg = -(-size // conn)  # ceil division
    errors = []

    def worker(i, start, end, part, tmp):
        target = end - start + 1
        if os.path.exists(part) and os.path.getsize(part) == target:
            return
        last = None
        for _ in range(30):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                    got = 0
                    while True:
                        chunk = r.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                if got != target:
                    raise ValueError(f"part {i} size mismatch got={got} want={target}")
                os.replace(tmp, part)
                return
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(3)
        errors.append((i, str(last)))

    jobs = []
    for i in range(conn):
        start = i * seg
        if start >= size:
            continue
        end = min((i + 1) * seg - 1, size - 1)
        part = os.path.join(partdir, f"part_{i:04d}")
        tmp = part + ".tmp"
        jobs.append((i, start, end, part, tmp))

    with ThreadPoolExecutor(max_workers=conn) as ex:
        list(ex.map(lambda j: worker(*j), jobs))

    if errors:
        print(f"[fetch] {len(errors)} parts failed; re-run to resume.")
        for i, e in errors:
            print(f"  part {i}: {e}")
        sys.exit(1)

    with open(out, "wb") as fo:
        for j in jobs:
            part = j[3]
            if os.path.exists(part):
                with open(part, "rb") as fi:
                    shutil.copyfileobj(fi, fo)

    if os.path.getsize(out) != size:
        print("[fetch] final size mismatch", flush=True)
        sys.exit(1)

    shutil.rmtree(partdir, ignore_errors=True)
    print(f"[fetch] done: {out} ({size} bytes verified)", flush=True)


if __name__ == "__main__":
    fetch(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 64)