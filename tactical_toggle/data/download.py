"""Download SkillCorner open data on demand.

Every part of the project gets its data through the `ensure_*` functions below.
A file is downloaded only when it is missing (or incomplete) in the local data
folder, and every download is checked against `manifest.json`, which pins the
exact size and hash of each file at one SkillCorner commit. The project never
depends on data that happens to be on disk already.

Local data folder: `<project>/data/skillcorner/` (override with $TT_DATA_DIR).
Its layout mirrors `data/` in https://github.com/SkillCorner/opendata.

Everything SkillCorner publishes, and how to get it
---------------------------------------------------
Used by Tactical Toggle:
  matches.json                                  list of the 20 matches
      ensure_matches_index()
  matches/{id}/{id}_match.json                  lineups, player roles, pitch size
      ensure_match(id, ["match"])
  matches/{id}/{id}_tracking_extrapolated.jsonl tracking at 10 fps (Git LFS, ~89 MB each)
      ensure_match(id, ["tracking"])
  matches/{id}/{id}_dynamic_events.csv          dynamic events (passing options, xthreat, ...)
      ensure_match(id, ["events"])
  matches/{id}/{id}_phases_of_play.csv          phases of play
      ensure_match(id, ["phases"])
  Dynamic Events / Phases of Play spec PDFs     column definitions
      ensure_specs()

Not used yet, available for later:
  aggregates/aus1league_*_20242025.csv          season-level physical, off-ball-run, passing aggregates
      ensure_aggregates()
  bodypose/MANIFEST.json, README.md, sample     body pose for one phase of 1925299
      ensure_bodypose_sample()
  Hugging Face SkillCorner/opendata-bodypose    full body pose, matches 1925299 and 1996435
  raw/{id}.jsonl.zip                            (~0.6 GB zipped each, ~3.3 GB unzipped)
      ensure_bodypose_full(id)

Command line
------------
  python -m tactical_toggle.data.download                      # all match files (default)
  python -m tactical_toggle.data.download --what specs aggregates
  python -m tactical_toggle.data.download --what all           # everything, incl. ~1.3 GB of body pose
  python -m tactical_toggle.data.download --match-ids 1927964 --kinds tracking
  python -m tactical_toggle.data.download --verify             # re-hash files already on disk
  python -m tactical_toggle.data.download --build-manifest     # regenerate manifest.json from GitHub
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

REPO = "SkillCorner/opendata"
# Pinned SkillCorner commit ("Refresh four matches to dynamic events v3", 2026-09-14).
# To move to a newer release: change this, then run --build-manifest.
OPENDATA_COMMIT = "4340d274572876239c154c90bc507a9b3250a656"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{OPENDATA_COMMIT}/data/"
LFS_URL = f"https://media.githubusercontent.com/media/{REPO}/{OPENDATA_COMMIT}/data/"
TREE_API = f"https://api.github.com/repos/{REPO}/git/trees/{OPENDATA_COMMIT}?recursive=1"

SPEC_URLS = {
    "specs/dynamic_events_csv_specifications.pdf": (
        "https://26560301.fs1.hubspotusercontent-eu1.net/hubfs/26560301/Guides/"
        "Dynamic%20Events/20250216%20-%20Dynamic%20Events%20CSV%20Specifications.pdf"
    ),
    "specs/phases_of_play_csv_specifications.pdf": (
        "https://26560301.fs1.hubspotusercontent-eu1.net/hubfs/26560301/Guides/"
        "Phases%20of%20Play/20250216%20-%20Phases%20of%20Play%20CSV%20Specifications.pdf"
    ),
}

MATCH_FILES = {
    "match": "{id}_match.json",
    "tracking": "{id}_tracking_extrapolated.jsonl",
    "events": "{id}_dynamic_events.csv",
    "phases": "{id}_phases_of_play.csv",
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TT_DATA_DIR", PROJECT_ROOT / "data" / "skillcorner"))
MANIFEST_PATH = Path(__file__).with_name("manifest.json")

_CHUNK = 1 << 20
_RETRIES = 3


# --------------------------------------------------------------------------- core


def _manifest() -> dict:
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def _hashers(entry: dict) -> dict:
    """Hash objects matching what the manifest records for this file."""
    h = {}
    if "sha256" in entry:
        h["sha256"] = hashlib.sha256()
    if "git_sha1" in entry:
        # Git blob hash: sha1 over "blob <size>\0" + content.
        h["git_sha1"] = hashlib.sha1(b"blob %d\0" % entry["size"])
    return h


def _matches_manifest(path: Path, entry: dict) -> bool:
    hashers = _hashers(entry)
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            for h in hashers.values():
                h.update(chunk)
    return all(h.hexdigest() == entry[k] for k, h in hashers.items())


def _download(url: str, dest: Path, entry: dict | None) -> None:
    """Stream `url` to `dest`, checking size and hash before it replaces anything."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, _RETRIES + 1):
        try:
            hashers = _hashers(entry) if entry else {}
            size = 0
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in r.iter_content(_CHUNK):
                        f.write(chunk)
                        size += len(chunk)
                        for h in hashers.values():
                            h.update(chunk)
            if entry and size != entry["size"]:
                raise IOError(f"size {size} != expected {entry['size']}")
            for k, h in hashers.items():
                if h.hexdigest() != entry[k]:
                    raise IOError(f"{k} mismatch")
            os.replace(part, dest)
            return
        except (requests.RequestException, IOError) as e:
            part.unlink(missing_ok=True)
            if attempt == _RETRIES:
                raise RuntimeError(f"download failed for {url}: {e}") from e
            print(f"  retry {attempt}/{_RETRIES - 1} after error: {e}", file=sys.stderr)
            time.sleep(2 * attempt)


def ensure_file(rel: str, verify: bool = False) -> Path:
    """Return the local path of a manifest file, downloading it if missing or incomplete.

    An existing file is reused when its size matches the manifest (a leftover
    Git LFS pointer never does). With verify=True its hash is checked too.
    """
    entry = _manifest()["files"][rel]
    path = DATA_DIR / rel
    if path.exists() and path.stat().st_size == entry["size"]:
        if not verify or _matches_manifest(path, entry):
            return path
        print(f"  {rel}: hash mismatch, downloading again", file=sys.stderr)
    url = entry.get("url") or (LFS_URL if entry.get("lfs") else RAW_URL) + rel
    print(f"  downloading {rel} ({entry['size'] / 1e6:.1f} MB)")
    _download(url, path, entry)
    return path


# --------------------------------------------------------------------------- per data type


def ensure_matches_index(verify: bool = False) -> Path:
    return ensure_file("matches.json", verify)


def match_ids() -> list[int]:
    with open(ensure_matches_index()) as f:
        return sorted(m["id"] for m in json.load(f))


def ensure_match(match_id: int, kinds=tuple(MATCH_FILES), verify: bool = False) -> dict[str, Path]:
    """Files of one match, keyed by kind ("match", "tracking", "events", "phases")."""
    return {
        k: ensure_file(f"matches/{match_id}/" + MATCH_FILES[k].format(id=match_id), verify)
        for k in kinds
    }


def ensure_all_matches(kinds=tuple(MATCH_FILES), verify: bool = False) -> dict[int, dict[str, Path]]:
    return {mid: ensure_match(mid, kinds, verify) for mid in match_ids()}


def ensure_specs() -> dict[str, Path]:
    """SkillCorner's CSV specification PDFs (not versioned, so not hash-checked)."""
    out = {}
    for rel, url in SPEC_URLS.items():
        path = DATA_DIR / rel
        if not path.exists():
            print(f"  downloading {rel}")
            _download(url, path, None)
        out[rel] = path
    return out


def ensure_aggregates(verify: bool = False) -> list[Path]:
    """Season-level aggregates (not used yet)."""
    rels = sorted(r for r in _manifest()["files"] if r.startswith("aggregates/"))
    return [ensure_file(r, verify) for r in rels]


def ensure_bodypose_sample(verify: bool = False) -> list[Path]:
    """Body pose manifest, README and one-phase sample (not used yet)."""
    rels = sorted(
        r for r in _manifest()["files"]
        if r.startswith("bodypose/") and not r.startswith("bodypose/raw/")
    )
    return [ensure_file(r, verify) for r in rels]


def bodypose_match_ids() -> list[int]:
    return sorted(int(Path(r).name.split(".")[0])
                  for r in _manifest()["files"] if r.startswith("bodypose/raw/"))


def ensure_bodypose_full(match_id: int, verify: bool = False) -> Path:
    """Full body pose for one match from Hugging Face (~0.6 GB zipped; not used yet)."""
    return ensure_file(f"bodypose/raw/{match_id}.jsonl.zip", verify)


# --------------------------------------------------------------------------- manifest


def build_manifest() -> dict:
    """Rebuild manifest.json from GitHub at OPENDATA_COMMIT (no local data involved)."""
    tree = requests.get(TREE_API, timeout=60).json()
    if tree.get("truncated"):
        raise RuntimeError("GitHub tree listing was truncated")
    files = {}
    for e in tree["tree"]:
        if e["type"] != "blob" or not e["path"].startswith("data/"):
            continue
        rel = e["path"][len("data/"):]
        if e["size"] < 1024:
            # Small blobs may be Git LFS pointers: the real file's hash and size are inside.
            text = requests.get(RAW_URL + rel, timeout=60).text
            if text.startswith("version https://git-lfs.github.com/spec/"):
                fields = dict(line.split(" ", 1) for line in text.strip().splitlines())
                files[rel] = {
                    "size": int(fields["size"]),
                    "sha256": fields["oid"].removeprefix("sha256:"),
                    "lfs": True,
                }
                continue
        files[rel] = {"size": e["size"], "git_sha1": e["sha"]}

    # Full body pose lives on Hugging Face; its sizes and hashes come from bodypose/MANIFEST.json.
    pose = requests.get(RAW_URL + "bodypose/MANIFEST.json", timeout=60).json()
    for name, info in pose["files"].items():
        files[f"bodypose/{name}"] = {
            "size": info["size_bytes"],
            "sha256": info["sha256"],
            "url": f"{pose['base_url']}/{name}",
        }

    manifest = {"repo": REPO, "commit": OPENDATA_COMMIT, "files": dict(sorted(files.items()))}
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    return manifest


# --------------------------------------------------------------------------- CLI

_WHAT = ["matches", "specs", "aggregates", "bodypose-sample", "bodypose-full", "all"]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Download SkillCorner open data into the local data folder.")
    p.add_argument("--what", nargs="+", choices=_WHAT, default=["matches"])
    p.add_argument("--match-ids", nargs="+", type=int, help="default: all matches")
    p.add_argument("--kinds", nargs="+", choices=list(MATCH_FILES), default=list(MATCH_FILES))
    p.add_argument("--verify", action="store_true", help="re-hash files already on disk")
    p.add_argument("--build-manifest", action="store_true", help="regenerate manifest.json and exit")
    args = p.parse_args(argv)

    if args.build_manifest:
        m = build_manifest()
        print(f"wrote {MANIFEST_PATH} ({len(m['files'])} files at {m['commit'][:8]})")
        return

    what = set(_WHAT[:-1]) if "all" in args.what else set(args.what)
    print(f"data folder: {DATA_DIR}")
    if "matches" in what:
        for mid in args.match_ids or match_ids():
            ensure_match(mid, args.kinds, args.verify)
    if "specs" in what:
        ensure_specs()
    if "aggregates" in what:
        ensure_aggregates(args.verify)
    if "bodypose-sample" in what:
        ensure_bodypose_sample(args.verify)
    if "bodypose-full" in what:
        for mid in bodypose_match_ids():
            ensure_bodypose_full(mid, args.verify)
    print("done")


if __name__ == "__main__":
    main()
