"""Display-only model catalog for the Windows model manager."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    title: str
    detail: str
    family: str
    theme: str


# Presentation metadata is keyed by the model's declared name. It must never
# be used to select an engine or infer runtime capabilities.
_KNOWN = {
    "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0": (0, "Swift IQ3_S", "IQ3_S  ·  Q8_0", "indigo"),
    "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0": (1, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-PLE-Q8_0", "IQ3_XXS  ·  Q8_0", "jade"),
    "ThinkingCap-Qwen4-35B-A3B-Q4_K_M-IQ4_NL": (2, "ThinkingCap Q4_K_M", "Q4_K_M  ·  IQ4_NL", "emerald"),
    "Swift-Qwen4-35B-A3B-Q4_K_M-IQ4_NL": (3, "Swift Q4_K_M", "Q4_K_M  ·  IQ4_NL", "violet"),
    "Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-Q8_0": (4, "GSQ Q4_K_S", "Q4_K_S  ·  Q8_0", "teal"),
    "Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL": (5, "Unsloth XL", "Q4_K_XL  ·  IQ4_NL", "blue"),
    "Qwen4-35B-A3B-UD-IQ4_XS-IQ4_NL": (6, "Unsloth IQ4", "IQ4_XS  ·  IQ4_NL", "amber"),
    "Qwen4-35B-A3B-GSQ-RCO-abliterated-Q8_0": (7, "GSQ Abliterated", "IQ3_XXS  ·  Q8_0", "rose"),
}
_FAMILY = "Qwen4-35B-A3B"
_QUANT = re.compile(r"(?<![A-Za-z0-9])(?:Q\d(?:_[A-Z0-9]+)*|IQ\d(?:_[A-Z0-9]+)*)(?![A-Za-z0-9])")


def _metadata(name):
    known = _KNOWN.get(name)
    if known:
        order, title, detail, theme = known
        return order, title, detail, _FAMILY, theme
    # Unknown metadata is deliberately conservative: only show quantization
    # labels that are explicitly present in the declared name.
    quants = _QUANT.findall(name)
    detail = "  ·  ".join(quants) if quants else ""
    family = _FAMILY if _FAMILY in name else ""
    return 100, name, detail, family, "slate"


def catalog(models_path):
    """Return visible model directories in friendly display order."""
    entries = []
    try:
        children = list(Path(models_path).iterdir())
    except OSError:
        return []
    for directory in children:
        if directory.name.startswith(".") or not (directory / "model.json").is_file():
            continue
        key = directory.name
        name = key
        try:
            with (directory / "model.json").open("r", encoding="utf-8-sig") as stream:
                data = json.load(stream)
            candidate = data.get("name") if isinstance(data, dict) else None
            if isinstance(candidate, str) and candidate.strip():
                name = candidate.strip()
        except (OSError, ValueError, TypeError, RecursionError):
            pass
        order, title, detail, family, theme = _metadata(name)
        entries.append(
            (order, name.casefold(), key.casefold(), Model(key, name, title, detail, family, theme))
        )

    entries.sort(key=lambda row: row[:3])
    # Keep recognizable titles while making same-name entries selectable.
    counts = {}
    for _, _, _, model in entries:
        counts[model.name.casefold()] = counts.get(model.name.casefold(), 0) + 1
    result = []
    for _, _, _, model in entries:
        if counts[model.name.casefold()] > 1:
            model = Model(
                model.key, model.name, f"{model.title} ({model.key})", model.detail, model.family, model.theme
            )
        result.append(model)
    return result
