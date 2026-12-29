"""Vendored Apache-2.0 OpenANI-1 inference package.

Upstream source: https://github.com/howdeploy/OpenANImates (models/openani-1/openani/)
Upstream commit: 24122dd8d2838d1573b142d704e0c6ea65828843
License: Apache License, Version 2.0 (see LICENSE and NOTICE in this directory).

IMPORTANT: Do NOT import submodules (which depend on torch/numpy/scipy) from the
FastAPI CPU sidecar process. Only server/scripts/openani_producer.py running inside
the isolated opt-in venv (DATA_DIR/venvs/openani) imports these modules.
"""
