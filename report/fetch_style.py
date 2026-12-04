"""Install the exact ICML 2026 style locally without redistributing the template."""

import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


URL = "https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip"
SHA256 = "8b29290f5828e176debb57ea9cc00252502973d55ea561a2f18a7f0a326bfc6c"
MEMBERS = ("icml2026.sty", "icml2026.bst", "fancyhdr.sty")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a locally downloaded copy of the official zip.")
    args = parser.parse_args()
    if args.archive is not None:
        body = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            body = response.read()
    if hashlib.sha256(body).hexdigest() != SHA256:
        raise SystemExit("The ICML style archive does not match the pinned official download.")
    with ZipFile(io.BytesIO(body)) as archive:
        for name in MEMBERS:
            Path(__file__).with_name(name).write_bytes(archive.read(name))


if __name__ == "__main__":
    main()
