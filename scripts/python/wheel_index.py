#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write a pip package index (PEP 503) of the wheels attached to a GitHub release.

The nightly wheels are assets of the python-nightly release; GitHub Pages serves this index of
them (.github/workflows/python-wheels.yml), so

    pip install --pre nemo-speech-cpp-cu13 \\
        --extra-index-url https://nvidia.github.io/NeMo-Speech.cpp/whl/nightly/

Input is one JSON object per line, {"name", "url", "digest"}, from
`gh api --paginate repos/OWNER/REPO/releases/ID/assets --jq '.[] | {name, url:
.browser_download_url, digest}'`. Only the newest --keep versions are indexed; the names of
older assets go to --prune for deletion. Needs the `packaging` distribution.
"""

from __future__ import annotations

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path

from packaging.utils import InvalidWheelFilename, parse_wheel_filename
from packaging.version import InvalidVersion


def _page(title: str, links: list[str]) -> str:
    body = "\n".join(f"    {link}<br/>" for link in links)
    return (
        "<!DOCTYPE html>\n<html>\n  <head>\n    <meta name=\"pypi:repository-version\" "
        f"content=\"1.0\">\n    <title>{html.escape(title)}</title>\n  </head>\n  <body>\n"
        f"{body}\n  </body>\n</html>\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", type=Path, required=True, help="JSON lines of release assets")
    parser.add_argument("--out", type=Path, required=True, help="index directory to write")
    parser.add_argument("--keep", type=int, required=True, help="newest versions to index")
    parser.add_argument("--prune", type=Path, help="write the names of older assets here")
    args = parser.parse_args()

    wheels = []
    for line in args.assets.read_text().splitlines():
        if line.strip():
            asset = json.loads(line)
            try:
                project, version, _, _ = parse_wheel_filename(asset["name"])
            except (InvalidWheelFilename, InvalidVersion):
                continue  # not a wheel
            wheels.append((asset, project, version))

    versions = sorted({v for _, _, v in wheels}, reverse=True)
    kept = set(versions[: args.keep])
    projects: dict[str, list[str]] = defaultdict(list)
    pruned = []
    for asset, project, version in sorted(wheels, key=lambda w: w[0]["name"]):
        if version not in kept:
            pruned.append(asset["name"])
            continue
        url = asset["url"]
        digest = asset.get("digest") or ""
        if digest.startswith("sha256:"):
            url += "#sha256=" + digest.removeprefix("sha256:")
        projects[project].append(f'<a href="{html.escape(url)}">{html.escape(asset["name"])}</a>')

    args.out.mkdir(parents=True, exist_ok=True)
    for project, links in projects.items():
        (args.out / project).mkdir(exist_ok=True)
        (args.out / project / "index.html").write_text(_page(f"Links for {project}", links))
    root_links = [f'<a href="{p}/">{p}</a>' for p in sorted(projects)]
    (args.out / "index.html").write_text(_page("Simple index", root_links))
    if args.prune:
        args.prune.write_text("".join(f"{name}\n" for name in pruned))
    print(
        f"{args.out}: {sum(map(len, projects.values()))} wheels of {len(projects)} projects, "
        f"versions {', '.join(map(str, sorted(kept, reverse=True))) or '-'}; "
        f"{len(pruned)} older assets to prune"
    )


if __name__ == "__main__":
    main()
