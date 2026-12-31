# `notebooks/` — Google Colab & Training Scripts

Ready-to-run notebooks and research spikes for offloading GPU workloads (`Qwen3-TTS`, GPU `face3d`, RAG rerankers) without needing a dedicated local NVIDIA GPU.

## Contents

- `Amadeus_GPU_Worker_Colab.ipynb` — **Canonical 3-cell fast-boot notebook** (`REPO_REF = "main"` default). Installs/restores cached `tar.zst` venv from Google Drive, syncs HF cache to `/content/hf_cache`, auto-fetches pinned `LAM_Audio2Expression` weights when enabled, starts `server/gpu_worker/main.py` on `127.0.0.1`, probes tunnels via DoH TCP `443`, and prints a single `https://...#token=...` URL for 1-click connection in **Setup → VOICE**.
- `Amadeus_Qwen3_TTS_Colab.ipynb` — Legacy 1-cell redirect pointing to `Amadeus_GPU_Worker_Colab.ipynb`.
- `Amadeus_Qwen3_TTS_PTBR_LoRA.ipynb` — LoRA fine-tuning helper for PT-BR voice adaptation experiments.
- `spike_faster_qwen3.py` / `spike_lam_audio2exp.py` — Standalone verification scripts used during engine bring-up.

## Conventions

- Keep default `REPO_REF = "main"` in `Amadeus_GPU_Worker_Colab.ipynb` (never leave feature branch names committed).
- Never commit personal Drive paths, Hugging Face tokens, tunnel tokens, or generated `#token=` URLs.
- Print worker secrets only in the final `#fragment` output cell so they stay client-side and out of HTTP request logs.
