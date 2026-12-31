## Summary

<!-- Briefly describe what changed and why. -->

## Hardware Tier Tested

- [ ] CPU-only (`0 GB` extra neural VRAM)
- [ ] Local NVIDIA GPU (`6–12 GB` / `16 GB+`)
- [ ] Remote Google Colab GPU Worker (`Amadeus_GPU_Worker_Colab.ipynb`)
- [ ] Docs / CI only

## Checklist

- [ ] Desktop sidecar lockfiles (`server/requirements-desktop.txt`, `server/requirements-vision-optin.txt`) contain **zero `torch` and zero `grpcio`**.
- [ ] All 4 UI dictionaries updated in sync (`src/i18n/{en,pt,ja,zh}.ts`) if UI strings changed.
- [ ] Any new Model Hub pack is commit-pinned, uses fail-closed SHA-256 verification, and uses zero `pickle`.
- [ ] Zero copyrighted assets, private notes, API keys, or tokens committed or logged (no tokens in query strings).
- [ ] Ran targeted checks matching the files touched:
  - [ ] `npm run typecheck`
  - [ ] `npm run test:frontend`
  - [ ] `npx vite build`
  - [ ] `AMADEUS_EMBEDDING_MODEL=minilm python -m unittest discover -s tests` (from `server/`)
  - [ ] `AMADEUS_EMBEDDING_MODEL=minilm python server/scripts/run_evals.py --offline --no-save`
