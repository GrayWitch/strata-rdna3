"""Offline readiness check for the isolated Windows HIP NemoChonk preview.

Does not execute the supplied files, register a Hub backend or download anything.
Pins: Niko1221/Strata v0.2.35, Control 0.1.85 nemochonk_family.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

VERSION = "0.1.85"
EXE = "strata-nemochonk.exe"
MANIFEST_SHA = "c28767bd9c3f4818cd3f41a31eb30d7be6e41270202b3ec62504802fd97fa2f2"
CONTROL_FILES = {
    "python/python.exe": "5d4228a6447fbd60653132ca692fbcf1da95c8229b05ad50176f5046b2401e90",
    "serve/server.py": "6b35395723dfd50ede359d2fce4d7ca93495c8e5b4b893f2b28d34ddaf4fd863",
}
MODELS = {
    "NemoChonk-Nano-95B-A7B-Ultra.strata": (50_699_124_736, "ee07f145f15acf958082bae3028c328d13b88d1acc2140597dc1cffc2c84eb1c"),
    "NemoChonk-Nano-95B-A7B-Compact.strata": (38_153_666_560, "27d479070590101277acbeed0efdc0c525b0ee06bbc5b14d464e208560a60812"),
}
TOKENIZER = {
    "tekken.json": (33_528_416, "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"),
    "tokenizer.json": (22_176_222, "d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3"),
    "chat_template.jinja": (3_117, "e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093"),
    "generation_config.json": (168, "cb53cc295b30798eca63e152db641fd89ef51bc06908fb1d99327d1a90998906"),
}


def _local(path: Path) -> Path:
    path = Path(path)
    if not path.is_absolute() or path.as_posix().startswith("//"):
        raise ValueError(f"Expected an absolute local path: {path}")
    return path


def _check(path: Path, sha: str, size: int | None = None) -> None:
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        raise ValueError(f"Missing file or wrong size: {path}")
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            h.update(block)
    if h.hexdigest() != sha:
        raise ValueError(f"SHA-256 mismatch: {path}")


def inspect_bundle(control: Path, engine: Path, model: Path | None = None) -> dict:
    control, engine = _local(control), _local(engine)
    if (control / "VERSION").read_text(encoding="utf8").strip() != VERSION:
        raise ValueError("Wrong Control version")
    for name, digest in CONTROL_FILES.items():
        _check(control / name, digest)
    for name in ("serve/nemochonk_kind.py", "tools/nemochonk_tokenizer.py", "serve/nemochonk_dialect.py"):
        if not (control / name).is_file():
            raise ValueError(f"Control is missing {name}")
    manifest = engine / "engine-component.json"
    _check(manifest, MANIFEST_SHA)
    component = json.loads(manifest.read_bytes())
    expected = {"schema_version": 2, "id": "strata-nemochonk", "version": VERSION,
                "platform": "windows-x86_64", "backend": "hip", "entrypoint": EXE}
    if any(component.get(k) != v for k, v in expected.items()) or "gfx1100" not in component["archs"]:
        raise ValueError("Expected the Windows HIP gfx1100 engine")
    # The pinned manifest includes other GPU architectures not needed by this card.
    for item in component["files"]:
        name = item["path"]
        if "gfx" not in name or "gfx1100" in name:
            _check(engine / name, item["sha256"], item["bytes"])
    result = {"engine": expected, "control_version": VERSION, "model_verified": False}
    if model is None:
        return result
    model = _local(model)
    if model.name not in MODELS:
        raise ValueError("Expected a Compact or Ultra main .strata pack, not GGUF, DMTP5 or Vision")
    for name, (size, digest) in TOKENIZER.items():
        _check(model.parent / "tokenizer" / name, digest, size)
    size, digest = MODELS[model.name]
    _check(model, digest, size)
    return dict(result, model_verified=True, model=str(model))


def preview_config(engine: Path, model: Path, ctx: int, state: Path) -> dict:
    """Text-only Control config, NOT a command for our Qwen4 server or a model fit guarantee."""
    model, state, engine = _local(model), _local(state), _local(engine)
    if model.name not in MODELS or ctx not in (8192, 65536, 131072, 262144):
        raise ValueError("Unsupported model or context")
    name = "nemochonk-" + model.stem.rsplit("-", 1)[1].lower()
    return {"arch": "nemochonk", "backend": "hip", "model_name": name,
            "exe": str(engine / EXE), "cwd": str(engine), "model": str(model),
            "tokenizer": str(state / name / "tokenizer-serve"),
            "args": ["--model", str(model), "--ctx", str(ctx)], "ctx": ctx}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Optional: verify the entire main pack and tokenizer by SHA-256")
    parser.add_argument("--ctx", type=int, choices=(8192, 65536, 131072, 262144), default=8192)
    args = parser.parse_args()
    try:
        report = inspect_bundle(args.control, args.engine, args.model)
        if args.model:
            report["config_preview"] = preview_config(args.engine, args.model, args.ctx, Path.cwd() / "state")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
