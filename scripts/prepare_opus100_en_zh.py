#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import random
import tarfile
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://object.pouta.csc.fi/OPUS-100/v1.0/opus-100-corpus-en-zh-v1.0.tar.gz"


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    urllib.request.urlretrieve(url, target)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_member(archive: tarfile.TarFile, suffix: str) -> tarfile.TarInfo:
    candidates = [
        member
        for member in archive.getmembers()
        if member.isfile() and "train" in member.name and member.name.endswith(suffix)
    ]
    if not candidates:
        raise RuntimeError(f"could not find OPUS-100 train file ending in {suffix}")
    return sorted(candidates, key=lambda member: member.name)[0]


def reservoir_sample(pairs, sample_size: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    sample: list[tuple[str, str]] = []
    for index, pair in enumerate(pairs, start=1):
        if len(sample) < sample_size:
            sample.append(pair)
            continue
        replacement = rng.randint(1, index)
        if replacement <= sample_size:
            sample[replacement - 1] = pair
    return sample


def iter_pairs(archive_path: Path):
    with tarfile.open(archive_path, "r:gz") as archive:
        source_member = find_member(archive, ".en")
        target_member = find_member(archive, ".zh")
        source_file = archive.extractfile(source_member)
        target_file = archive.extractfile(target_member)
        if source_file is None or target_file is None:
            raise RuntimeError("could not open OPUS-100 train members")
        for source, target in zip(source_file, target_file):
            yield source.decode("utf-8").strip(), target.decode("utf-8").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--cache-dir", default=".cache/opus100")
    parser.add_argument("--output", default="data/opus100_en_zh_sample.tsv")
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    archive_path = Path(args.cache_dir) / "opus-100-corpus-en-zh-v1.0.tar.gz"
    download(args.url, archive_path)
    sample = reservoir_sample(iter_pairs(archive_path), args.sample_size, args.seed)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for source, target in sample:
            if source and target:
                handle.write(f"{source}\t{target}\n")

    checksum_path = output.with_suffix(output.suffix + ".sha256")
    checksum_path.write_text(f"{sha256(output)}  {output.name}\n", encoding="utf-8")
    print(f"wrote {len(sample)} pairs to {output}")
    print(f"archive_sha256={sha256(archive_path)}")
    print(f"sample_sha256={sha256(output)}")


if __name__ == "__main__":
    main()
