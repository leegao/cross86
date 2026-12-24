#!/usr/bin/env python3
"""Cache and install Debian trixie (arm64) Xvfb + X11/GL/Vulkan/FreeType deps
into the local Hangover Wine rootfs using host python3 + dpkg-deb + tar.

All downloaded files are cached under <cache-dir>/debs/ so subsequent runs
work completely offline and can be packaged up easily.
"""

from __future__ import annotations

import argparse
import lzma
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

DEBIAN_MIRROR = "https://deb.debian.org/debian"
SUITE = "trixie"
ARCH = "arm64"
PACKAGES_URL = f"{DEBIAN_MIRROR}/dists/{SUITE}/main/binary-{ARCH}/Packages.xz"

DEFAULT_PACKAGES = [
    "xvfb",
    "libx11-6",
    "libxext6",
    "libxrender1",
    "libxrandr2",
    "libxi6",
    "libxcursor1",
    "libxfixes3",
    "libxinerama1",
    "libxxf86vm1",
    "libxcomposite1",
    "libxkbregistry0",
    "libxkbcommon0",
    "libfreetype6",
    "libfontconfig1",
    "fonts-dejavu-core",
    "libgl1",
    "libegl1",
    "libglx-mesa0",
    "libegl-mesa0",
    "libgl1-mesa-dri",
    "libvulkan1",
    "mesa-vulkan-drivers",
]

DEP_STRIP_RE = re.compile(r"\s*(\([^)]*\)|\[[^\]]*\]|:any|:native)")


def parse_stanzas(text: str) -> list[dict[str, str]]:
    stanzas: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    last_key: str | None = None
    for line in text.splitlines():
        if not line.strip():
            if cur:
                stanzas.append(cur)
                cur = {}
                last_key = None
            continue
        if line[0] in (" ", "\t"):
            if last_key is not None:
                cur[last_key] += "\n" + line
            continue
        if ":" in line:
            key, val = line.split(":", 1)
            cur[key] = val.strip()
            last_key = key
    if cur:
        stanzas.append(cur)
    return stanzas


def parse_dep_groups(field: str) -> list[list[str]]:
    groups: list[list[str]] = []
    if not field:
        return groups
    for part in field.split(","):
        alts: list[str] = []
        for alt in part.split("|"):
            name = DEP_STRIP_RE.sub("", alt).strip()
            if name:
                alts.append(name)
        if alts:
            groups.append(alts)
    return groups


def download_file(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[x11-deps] Downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "cross86-local-runner/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dest)


def load_installed(status_path: Path) -> set[str]:
    installed: set[str] = set()
    if not status_path.is_file():
        return installed
    for stanza in parse_stanzas(status_path.read_text(encoding="utf-8", errors="replace")):
        pkg = stanza.get("Package")
        status = stanza.get("Status", "")
        if pkg and "installed" in status.split():
            installed.add(pkg)
            provides = stanza.get("Provides", "")
            for group in parse_dep_groups(provides):
                for alt in group:
                    installed.add(alt)
    return installed


def load_repo_index(debs_dir: Path, refresh: bool) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    pkg_xz = debs_dir / f"Packages-{SUITE}-{ARCH}.xz"
    if refresh or not pkg_xz.is_file():
        download_file(PACKAGES_URL, pkg_xz)
    else:
        print(f"[x11-deps] Using cached index: {pkg_xz}", flush=True)

    raw = lzma.decompress(pkg_xz.read_bytes()).decode("utf-8", errors="replace")
    packages: dict[str, dict[str, str]] = {}
    provides_map: dict[str, list[str]] = {}
    for stanza in parse_stanzas(raw):
        name = stanza.get("Package")
        if not name:
            continue
        packages[name] = stanza
        for group in parse_dep_groups(stanza.get("Provides", "")):
            for virt in group:
                provides_map.setdefault(virt, []).append(name)
    return packages, provides_map


def resolve_closure(
    roots: list[str],
    packages: dict[str, dict[str, str]],
    provides_map: dict[str, list[str]],
    installed: set[str],
) -> list[dict[str, str]]:
    wanted: set[str] = set()
    queue: list[str] = list(roots)

    while queue:
        pkg = queue.pop(0)
        if pkg in wanted:
            continue
        if pkg not in packages:
            providers = provides_map.get(pkg, [])
            if providers:
                pkg = providers[0]
            else:
                print(f"[x11-deps] WARNING: package not found in index: {pkg}", file=sys.stderr)
                continue
        if pkg in wanted:
            continue
        wanted.add(pkg)
        stanza = packages[pkg]
        for field in ("Pre-Depends", "Depends"):
            for alts in parse_dep_groups(stanza.get(field, "")):
                if any(a in wanted or a in installed for a in alts):
                    continue
                chosen = None
                for a in alts:
                    if a in packages:
                        chosen = a
                        break
                    provs = provides_map.get(a, [])
                    if provs and provs[0] in packages:
                        chosen = provs[0]
                        break
                if chosen and chosen not in wanted:
                    queue.append(chosen)

    # Return sorted deterministically
    return [packages[name] for name in sorted(wanted)]


def extract_deb(deb_path: Path, rootfs: Path) -> None:
    dpkg_deb = subprocess.Popen(
        ["dpkg-deb", "--fsys-tarfile", str(deb_path)],
        stdout=subprocess.PIPE,
    )
    assert dpkg_deb.stdout is not None
    tar_rc = subprocess.call(
        ["tar", "-xf", "-", "-C", str(rootfs), "--keep-directory-symlink"],
        stdin=dpkg_deb.stdout,
    )
    dpkg_deb.stdout.close()
    deb_rc = dpkg_deb.wait()
    if deb_rc != 0 or tar_rc != 0:
        raise RuntimeError(f"Failed to extract {deb_path} (dpkg-deb={deb_rc}, tar={tar_rc})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, help="REPOROOT/predownloaded directory")
    parser.add_argument("--rootfs", required=True, help="Path to debian-arm64-rootfs")
    parser.add_argument("--refresh-index", action="store_true", help="Re-download Packages.xz")
    parser.add_argument("--force", action="store_true", help="Re-extract even if marker exists")
    parser.add_argument("packages", nargs="*", help="Override default package list")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir).resolve()
    rootfs = Path(args.rootfs).resolve()
    debs_dir = cache_dir / "debs"
    debs_dir.mkdir(parents=True, exist_ok=True)
    marker = rootfs.parent / ".x11-deps-installed"

    xvfb_bin = rootfs / "usr/bin/Xvfb"
    libx11 = rootfs / "usr/lib/aarch64-linux-gnu/libX11.so.6"
    if (
        not args.force
        and marker.is_file()
        and xvfb_bin.is_file()
        and libx11.exists()
        and "headless_stubs" not in os.path.realpath(libx11)
    ):
        print("[x11-deps] Xvfb and real X11/GL/Vulkan libs already installed.")
        return 0

    if not rootfs.is_dir():
        print(f"[x11-deps] ERROR: rootfs not found: {rootfs}", file=sys.stderr)
        return 1

    roots = args.packages if args.packages else DEFAULT_PACKAGES
    installed = load_installed(rootfs / "var/lib/dpkg/status")
    packages, provides_map = load_repo_index(debs_dir, args.refresh_index)

    # Even if a stubbed library appears in dpkg/status, force-include our explicit roots.
    resolved = resolve_closure(roots, packages, provides_map, installed - set(roots))
    print(f"[x11-deps] Resolved {len(resolved)} packages to cache & extract.", flush=True)

    deb_paths: list[Path] = []
    for stanza in resolved:
        rel = stanza.get("Filename")
        if not rel:
            continue
        filename = os.path.basename(rel)
        dest = debs_dir / filename
        if not dest.is_file() or dest.stat().st_size == 0:
            download_file(f"{DEBIAN_MIRROR}/{rel}", dest)
        deb_paths.append(dest)

    print(f"[x11-deps] Extracting {len(deb_paths)} .deb packages into {rootfs} ...", flush=True)
    for deb in deb_paths:
        extract_deb(deb, rootfs)

    # Verify libX11.so.6 is no longer pointing to libwine_headless_stubs.so
    if not xvfb_bin.is_file():
        print("[x11-deps] ERROR: /usr/bin/Xvfb missing after extraction!", file=sys.stderr)
        return 1
    os.chmod(xvfb_bin, 0o755)
    real_x11 = os.path.realpath(libx11) if libx11.exists() or libx11.is_symlink() else ""
    if "headless_stubs" in real_x11 or not real_x11:
        print(f"[x11-deps] ERROR: libX11.so.6 still invalid ({real_x11})!", file=sys.stderr)
        return 1

    # Ensure rootfs has writable /tmp/.X11-unix target and marker.
    (rootfs / "tmp/.X11-unix").mkdir(parents=True, exist_ok=True)
    marker.write_text("\n".join(p.name for p in deb_paths) + "\n", encoding="utf-8")
    print(f"[x11-deps] Done. Xvfb ready; libX11.so.6 -> {os.path.basename(real_x11)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
