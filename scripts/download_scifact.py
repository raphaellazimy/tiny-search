"""Download the SciFact test collection into data/scifact (not committed).

SciFact (Wadden et al., 2020), as packaged by the BEIR benchmark: about 5,000
scientific abstracts, and claims for which some abstracts are evidence.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
TARGET = Path(__file__).resolve().parent.parent / "data" / "scifact"
# Only these members are extracted, to fixed paths: a crafted archive cannot
# write anywhere else.
FILES = ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"]


def main() -> None:
    if all((TARGET / name).is_file() for name in FILES):
        print(f"Already downloaded in {TARGET}")
        return

    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    for name in FILES:
        destination = TARGET / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive.read(f"scifact/{name}"))
    print(f"Saved in {TARGET}")


if __name__ == "__main__":
    main()
