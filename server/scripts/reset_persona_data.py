#!/usr/bin/env python3
"""Safely backs up server/data/amadeus.db and resets local SQLite (WAL + FTS5 + sqlite-vec) for a clean 3-persona boot.

Usage:
    python server/scripts/reset_persona_data.py --yes
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SERVER_DIR = SCRIPT_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.core.config import CHROMA_DIR, DATA_DIR, SQLITE_PATH


def reset_local_data(dry_run: bool = False, purge_legacy_chroma: bool = False) -> Path | None:
    backup_path: Path | None = None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backups_dir = DATA_DIR / "backups"

    if SQLITE_PATH.exists():
        backups_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backups_dir / f"amadeus_pre_persona_split_{stamp}.db"
        if not dry_run:
            shutil.copy2(SQLITE_PATH, backup_path)
            for suffix in ("", "-wal", "-shm"):
                p = Path(f"{SQLITE_PATH}{suffix}")
                if p.exists():
                    p.unlink()

    if purge_legacy_chroma and CHROMA_DIR.exists() and not dry_run:
        shutil.rmtree(CHROMA_DIR, ignore_errors=True)

    return backup_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Backup and reset local Amadeus SQLite (sqlite-vec) data.")
    parser.add_argument("--yes", action="store_true", help="Confirm destructive reset (after automatic backup).")
    parser.add_argument("--purge-legacy-chroma", action="store_true", help="Also delete legacy memory_db/ directory.")
    args = parser.parse_args()

    if not args.yes:
        print("Dry-run mode. Pass --yes to back up server/data/amadeus.db and reset SQLite.")
        print(f"Target DB: {SQLITE_PATH}")
        return 0

    backup = reset_local_data(dry_run=False, purge_legacy_chroma=args.purge_legacy_chroma)
    if backup:
        print(f"Backup saved to: {backup}")
    print("Local SQLite cleared. Restart the FastAPI server to seed the 3 personas cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
