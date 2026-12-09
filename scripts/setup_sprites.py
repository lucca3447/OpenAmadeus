#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenAmadeus Companion - Utilitário de Verificação de Sprites da Persona
========================================================================
Este script verifica a presença do pacote opcional de sprites visuais
para a persona Makise Kurisu no OpenAmadeus Companion.

Nota de Direitos Autorais:
Os sprites visuais originais de Steins;Gate são propriedade exclusiva da
MAGES. / 5pb. / Chiyomaru Studio e NÃO são distribuídos neste repositório.
"""

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

# Fix Windows console encoding for UTF-8 characters if possible
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = REPO_ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.services.sprites import sprite_manager
from app.services.sprites.steam_locator import find_sg0_chara_mpk

SPRITES_DIR = sprite_manager._kurisu_dir()
SPRI_RESOURCE_URL = "https://www.spriters-resource.com/pc_computer/steinsgate0/asset/108143/"


def import_from_archive_or_dir(source_path: Path):
    """Delegates .mpk, .zip, or folder import to the shared backend sprite_manager."""
    if not source_path.exists():
        print(f"[!] ERRO: O caminho informado não existe: {source_path}")
        return False
    try:
        def _cb(stage: str, cur: int, tot: int, msg: str) -> None:
            if cur in (1, tot) or (tot > 0 and cur % 25 == 0):
                print(f"    [{stage}] {cur}/{tot} — {msg}")

        res = sprite_manager.import_from_path(source_path, progress_cb=_cb)
        print(f"[OK] {res.get('imported', 0)} sprites importados (pack: {res.get('pack_id')}) em:\n     {SPRITES_DIR}")
        return True
    except Exception as exc:
        print(f"[!] ERRO na importação: {exc}")
        return False

def main():
    parser = argparse.ArgumentParser(
        description="OpenAmadeus Companion - Utilitário de Verificação e Importação de Sprites da Persona"
    )
    parser.add_argument(
        "--import",
        dest="import_path",
        type=str,
        help="Caminho para chara.mpk, arquivo .zip ou diretório contendo os sprites para importação automática.",
    )
    parser.add_argument(
        "--steam",
        action="store_true",
        help="Detecta e extrai automaticamente os 174 sprites da sua cópia Steam de STEINS;GATE 0.",
    )
    args = parser.parse_args()

    print("=" * 70)
    print(" OpenAmadeus Companion — Gestor de Assets Visuais da Persona")
    print("=" * 70)
    print(f"Diretório de destino: {SPRITES_DIR}\n")

    if args.steam:
        mpk = find_sg0_chara_mpk()
        if not mpk:
            print("[!] ERRO: STEINS;GATE 0 (USRDIR/chara.mpk) não detectado na Steam.")
            return 1
        print(f"[*] Detectado chara.mpk: {mpk}")
        if not import_from_archive_or_dir(mpk):
            return 1
        return 0

    if args.import_path:
        success = import_from_archive_or_dir(Path(args.import_path).expanduser().resolve())
        print("-" * 70)
        if not success:
            return 1

    if not SPRITES_DIR.exists():
        print("[!] Diretório de sprites não encontrado.")
        print("[*] Criando diretório vazio...")
        SPRITES_DIR.mkdir(parents=True, exist_ok=True)
        print("[✓] Diretório criado.")

    png_files = list(SPRITES_DIR.glob("*.png"))
    count = len(png_files)

    if count >= 170:
        print(f"[OK] SUCESSO: Pacote completo detectado com {count} sprites.")
        print("     A interface do OpenAmadeus Companion exibirá todas as expressões nativas.")
        return 0
    elif count > 0:
        print(f"[!] ATENÇÃO: Detectados {count} sprites (esperado: ~174).")
        print("     Expressões ausentes utilizarão a silhueta holográfica vetorial de fallback.")
        return 0
    else:
        print("[i] NENHUM SPRITE ENCONTRADO.")
        print("-" * 70)
        print("INFORMAÇÕES E ORIENTAÇÕES:")
        print("1. O OpenAmadeus Companion é 100% funcional sem qualquer sprite proprietário.")
        print("   Por padrão, ele utiliza a silhueta holográfica vetorial de fallback.")
        print()
        print("2. Caso deseje habilitar o visual completo de Makise Kurisu localmente:")
        print("   • Método A (Oficial via Steam/GOG):")
        print("     Extraia o arquivo 'chara.mpk' da sua cópia legítima de Steins;Gate 0")
        print("     utilizando a ferramenta open-source GARbro.")
        print()
        print("   • Método B (Referência Educacional & Preservação Comunitária):")
        print("     Consulte o arquivo de folhas de sprites documentado pela comunidade:")
        print(f"     -> {SPRI_RESOURCE_URL}")
        print()
        print("3. Como importar automaticamente:")
        print("   Se você já possui o arquivo .zip baixado ou extraído, execute:")
        print("     python scripts/setup_sprites.py --import \"C:\\caminho\\para\\arquivo.zip\"")
        print()


        print("4. Reinicie a interface web (npm run dev) após a importação.")
        print("-" * 70)
        return 1

if __name__ == "__main__":
    sys.exit(main())

