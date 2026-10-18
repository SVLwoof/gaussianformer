"""Download one scene of the Mip-NeRF 360 dataset (Barron et al., 2022; images CC BY 4.0 per smerf-3d.github.io) out
of the 12.5 GB archive by HTTP range requests: its COLMAP model (sparse/0) and the 4x downsampled images (images_4).

  python -m paper.real.fetch_mipnerf360 --scene bonsai --out data/mipnerf360
"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

URL = "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip"


class HttpFile:
    """Seekable read-only file over HTTP range requests, with read-ahead."""

    def __init__(self, url: str, chunk: int = 16 << 20):
        self.url, self.chunk, self.pos, self.start, self.buf = url, chunk, 0, 0, b""
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        out = b""
        while n > 0:
            if not self.start <= self.pos < self.start + len(self.buf):
                end = min(self.pos + max(self.chunk, n), self.size) - 1
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req) as r:
                    self.start, self.buf = self.pos, r.read()
            piece = self.buf[self.pos - self.start:self.pos - self.start + n]
            out += piece
            self.pos += len(piece)
            n -= len(piece)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="bonsai, counter, garden or kitchen (or any scene of the archive)")
    ap.add_argument("--out", type=Path, default=Path("data/mipnerf360"))
    a = ap.parse_args()
    z = zipfile.ZipFile(HttpFile(URL))
    names = [n for n in z.namelist() if n.startswith((f"{a.scene}/sparse/0/", f"{a.scene}/images_4/"))]
    names = [n for n in names if not n.endswith("/")]
    print(len(names), "files,", sum(z.getinfo(n).file_size for n in names) >> 20, "MB", flush=True)
    for i, n in enumerate(sorted(names, key=lambda n: z.getinfo(n).header_offset)):
        target = a.out / n
        assert a.out.resolve() in target.resolve().parents, n
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != z.getinfo(n).file_size:
            target.write_bytes(z.read(n))
        if i % 40 == 0:
            print(i, n, flush=True)
    print("done")


if __name__ == "__main__":
    main()
