"""Read-only Steam / GOG locator for the user's local STEINS;GATE 0 chara.mpk."""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
from typing import List, Optional

_GAME_FOLDERS = (
    "STEINS;GATE 0",
    "Steins;Gate 0",
    "STEINS GATE 0",
)

_RELATIVE_MPK_CANDIDATES = (
    Path("USRDIR") / "chara.mpk",
    Path("chara.mpk"),
)


def _read_windows_steam_paths() -> List[Path]:
    paths: List[Path] = []
    if sys.platform != "win32":
        return paths
    try:
        import winreg

        registry_targets = [
            (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
        ]
        for hive, subkey, value_name in registry_targets:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, value_name)
                    if isinstance(val, str) and val.strip():
                        p = Path(val.strip())
                        if p.is_dir() and p not in paths:
                            paths.append(p)
            except OSError:
                continue
    except Exception:
        pass
    return paths


def _parse_libraryfolders_vdf(vdf_path: Path) -> List[Path]:
    """Extracts Steam library root paths from steamapps/libraryfolders.vdf."""
    libs: List[Path] = []
    if not vdf_path.is_file():
        return libs
    try:
        text = vdf_path.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r'"path"\s+"([^"]+)"', text):
            raw = match.group(1).replace("\\\\", "\\")
            p = Path(raw)
            if p.is_dir() and p not in libs:
                libs.append(p)
    except OSError:
        pass
    return libs


def discover_steam_libraries() -> List[Path]:
    roots: List[Path] = []
    candidates: List[Path] = []
    if sys.platform == "win32":
        candidates.extend(_read_windows_steam_paths())
        for drive in ("C", "D", "E", "F", "G"):
            candidates.append(Path(f"{drive}:\\Program Files (x86)\\Steam"))
            candidates.append(Path(f"{drive}:\\SteamLibrary"))
            candidates.append(Path(f"{drive}:\\Games\\SteamLibrary"))
    else:
        home = Path.home()
        candidates.extend([
            home / ".local" / "share" / "Steam",
            home / ".steam" / "steam",
            home / "Library" / "Application Support" / "Steam",
        ])

    for base in candidates:
        if base.is_dir() and base not in roots:
            roots.append(base)
            for extra in _parse_libraryfolders_vdf(base / "steamapps" / "libraryfolders.vdf"):
                if extra not in roots:
                    roots.append(extra)
    return roots


def find_sg0_chara_mpk() -> Optional[Path]:
    """Returns the path to the user's local STEINS;GATE 0 chara.mpk if found, else None."""
    env_override = (os.environ.get("AMADEUS_SG0_MPK_PATH") or "").strip()
    if env_override:
        p = Path(env_override)
        if p.is_file():
            return p

    for lib in discover_steam_libraries():
        common = lib / "steamapps" / "common"
        if not common.is_dir():
            continue
        for folder in _GAME_FOLDERS:
            for rel in _RELATIVE_MPK_CANDIDATES:
                cand = common / folder / rel
                if cand.is_file():
                    return cand

    # Check common GOG / standalone install locations on Windows
    if sys.platform == "win32":
        for drive in ("C", "D", "E"):
            for base in (f"{drive}:\\GOG Games", f"{drive}:\\Games"):
                for folder in _GAME_FOLDERS:
                    for rel in _RELATIVE_MPK_CANDIDATES:
                        cand = Path(base) / folder / rel
                        if cand.is_file():
                            return cand

    return None
