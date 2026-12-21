# Vendored `callable-lipsync` Pure-JS Runtime (Apache-2.0)

- **Upstream:** `https://github.com/callabledev/callable-lipsync`
- **Version / Commit:** `v0.5.0` (`08a9b3c6e31ee67f2362f2c4afc4666133f44c82`)
- **License:** Apache License 2.0 (see `LICENSE` in this directory)
- **Vendored files:** `engine.js`, `arkit.js`, `index.js`, `index.d.ts`, `LICENSE` (zero model weights included).
- **Modifications (Apache-2.0 Section 4(b)):** `index.js` replaces the default `loader()` helper with a fail-closed error so no implicit `fetch` or `node:fs` calls exist; model weights are downloaded on demand via OpenAmadeus Model Hub with SHA-256 verification and served strictly from the local backend.
