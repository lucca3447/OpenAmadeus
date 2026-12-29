"""Zero-dependency Safetensors reader/writer for OpenANI-1 checkpoints.

Implements the standard Hugging Face Safetensors binary layout:
  [8-byte LE uint64 header_len][UTF-8 JSON header][contiguous LE tensor bytes]
so files are 100% compatible with `safetensors` and Hugging Face Hub inspection.
"""
import json
import struct
from pathlib import Path

import numpy as np
import torch

_TORCH_TO_ST = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}

_ST_TO_NP = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "F64": np.dtype("<f8"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "BOOL": np.dtype("?"),
}


def save_safetensors(path, tensors, metadata=None):
    """Write {name: torch.Tensor | np.ndarray} and optional {str: str} metadata to a .safetensors file."""
    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        val = tensors[name]
        if isinstance(val, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(val))
        elif torch.is_tensor(val):
            t = val.detach().cpu().contiguous()
        else:
            raise TypeError(f"Unsupported tensor type for {name}: {type(val)}")
        st_dtype = _TORCH_TO_ST.get(t.dtype)
        if st_dtype is None:
            raise TypeError(f"Unsupported dtype {t.dtype} for {name}")
        if t.dtype == torch.bfloat16:
            raw = t.view(torch.uint16).numpy().astype("<u2", copy=False).tobytes()
        else:
            raw = t.numpy().astype(_ST_TO_NP[st_dtype], copy=False).tobytes()
        end = offset + len(raw)
        header[name] = {"dtype": st_dtype, "shape": list(t.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad JSON header with spaces to 8-byte alignment (recommended by Safetensors spec)
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    tmp.replace(path)


def read_safetensors(path):
    """Read a .safetensors file -> (tensors_dict, metadata_dict)."""
    path = Path(path)
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data = f.read()

    metadata = header.pop("__metadata__", {})
    tensors = {}
    for name, info in header.items():
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        buf = memoryview(data)[start:end]
        if dtype == "BF16":
            arr = np.frombuffer(buf, dtype="<u2").reshape(shape).copy()
            tensors[name] = torch.from_numpy(arr).view(torch.bfloat16)
        else:
            arr = np.frombuffer(buf, dtype=_ST_TO_NP[dtype]).reshape(shape).copy()
            tensors[name] = torch.from_numpy(arr)
    return tensors, metadata


def _split_stats(stats_dict, prefix, tensors):
    scalars = {}
    for k, v in stats_dict.items():
        if torch.is_tensor(v) or isinstance(v, np.ndarray):
            tensors[f"{prefix}{k}"] = v
        else:
            scalars[k] = v
    return scalars


def save_body_checkpoint(path, pack):
    """Pack an OpenANI-1 body checkpoint dict into a single standard .safetensors file."""
    tensors = {
        "rest": np.asarray(pack["rest"]),
        "rig": np.asarray(pack["rig"]),
        "ae.offsets": pack["ae"]["offsets"],
        "body.offsets": pack["body"]["offsets"],
    }
    for k, v in pack["ae"]["weights"].items():
        tensors[f"ae.weights.{k}"] = v
    for k, v in pack["body"]["weights"].items():
        tensors[f"body.weights.{k}"] = v
    ae_scalars = _split_stats(pack["ae"]["stats"], "ae.stats.", tensors)
    body_scalars = _split_stats(pack["body"]["stats"], "body.stats.", tensors)
    metadata = {
        "format": "openani-1-body",
        "note": str(pack.get("note", "")),
        "ae_options": json.dumps(pack["ae"]["options"]),
        "body_options": json.dumps(pack["body"]["options"]),
        "ae_gestures": json.dumps(list(pack["ae"]["gestures"])),
        "body_gestures": json.dumps(list(pack["body"]["gestures"])),
        "ae_step": str(pack["ae"]["step"]),
        "body_step": str(pack["body"]["step"]),
        "ae_stats_scalars": json.dumps(ae_scalars),
        "body_stats_scalars": json.dumps(body_scalars),
    }
    save_safetensors(path, tensors, metadata)


def save_face_checkpoint(path, pack):
    """Pack an OpenANI-1 face checkpoint dict into a single standard .safetensors file."""
    tensors = {"offsets": pack["offsets"]}
    for k, v in pack["ema"].items():
        tensors[f"ema.{k}"] = v
    scalars = _split_stats(pack["stats"], "stats.", tensors)
    metadata = {
        "format": "openani-1-face",
        "note": str(pack.get("note", "")),
        "options": json.dumps(pack["options"]),
        "gestures": json.dumps(list(pack.get("gestures", ()))),
        "step": str(pack.get("step", 0)),
        "stats_scalars": json.dumps(scalars),
    }
    save_safetensors(path, tensors, metadata)


def load_checkpoint(path):
    """Load an OpenANI-1 body or face checkpoint strictly from .safetensors (zero pickle)."""
    path = Path(path)
    if path.suffix.lower() != ".safetensors":
        raise ValueError(
            f"Refusing non-safetensors checkpoint '{path.name}': only .safetensors is allowed (zero pickle)."
        )

    tensors, meta = read_safetensors(path)
    fmt = meta.get("format")
    if fmt == "openani-1-body":
        ae_weights, body_weights = {}, {}
        ae_stats = json.loads(meta.get("ae_stats_scalars", "{}"))
        body_stats = json.loads(meta.get("body_stats_scalars", "{}"))
        for k, v in tensors.items():
            if k.startswith("ae.weights."):
                ae_weights[k[len("ae.weights."):]] = v
            elif k.startswith("body.weights."):
                body_weights[k[len("body.weights."):]] = v
            elif k.startswith("ae.stats."):
                ae_stats[k[len("ae.stats."):]] = v
            elif k.startswith("body.stats."):
                body_stats[k[len("body.stats."):]] = v
        return {
            "ae": {
                "weights": ae_weights,
                "options": json.loads(meta["ae_options"]),
                "step": int(meta.get("ae_step", 0)),
                "stats": ae_stats,
                "gestures": json.loads(meta["ae_gestures"]),
                "offsets": tensors["ae.offsets"],
            },
            "body": {
                "weights": body_weights,
                "options": json.loads(meta["body_options"]),
                "step": int(meta.get("body_step", 0)),
                "stats": body_stats,
                "gestures": json.loads(meta["body_gestures"]),
                "offsets": tensors["body.offsets"],
            },
            "rest": tensors["rest"].numpy(),
            "rig": tensors["rig"].numpy(),
            "note": meta.get("note", ""),
        }
    if fmt == "openani-1-face":
        ema = {}
        stats = json.loads(meta.get("stats_scalars", "{}"))
        for k, v in tensors.items():
            if k.startswith("ema."):
                ema[k[len("ema."):]] = v
            elif k.startswith("stats."):
                stats[k[len("stats."):]] = v
        return {
            "ema": ema,
            "options": json.loads(meta["options"]),
            "step": int(meta.get("step", 0)),
            "stats": stats,
            "gestures": json.loads(meta["gestures"]),
            "offsets": tensors["offsets"],
            "note": meta.get("note", ""),
        }
    raise ValueError(f"Unknown OpenANI-1 safetensors format: {fmt!r}")
