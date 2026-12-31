"""Check an assembled candidate locally. Serve only its public site on loopback."""
import argparse
import functools
import hashlib
import http.server
import json
from pathlib import Path
import tarfile


def verify(root):
    site = root / "site"
    report = json.loads((root / "report.json").read_text())
    archive = root / report["npm"]["filename"]
    if archive.parent != root or archive.is_symlink():
        raise ValueError("Unexpected archive path")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != report["npm"]["sha256"]:
        raise ValueError("Archive mismatch")
    actual = {}
    for path in site.rglob("*"):
        if path.is_symlink():
            raise ValueError(str(path))
        if path.is_file():
            actual[path.relative_to(site).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != report["site"]:
        raise ValueError("Site contents changed")
    with tarfile.open(archive, "r:gz") as tar:
        script = tar.extractfile("package/tensoredge.min.js").read()
        if hashlib.sha256(script).hexdigest() != actual["assets/tensoredge.min.js"]:
            raise ValueError("Package and site use different bundles")
    print("PASS", report["spec"], archive, flush=True)
    return site


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8182)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[2] / "website/build/candidates"
    root = args.candidate
    if not root:
        reports = list(directory.glob("*/report.json"))
        if not reports:
            parser.error("Run npm run release:prepare first")
        root = max(reports, key=lambda p: p.stat().st_mtime_ns).parent
    folder = verify(root.resolve())
    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(folder))
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print("http://127.0.0.1:%s/" % args.port, flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
