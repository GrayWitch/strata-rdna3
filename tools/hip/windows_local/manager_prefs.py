"""Validated persistence for the Windows model manager's last ready settings."""

import json
import os
import tempfile
from pathlib import Path

_CONTEXTS = {"32K", "64K", "96K", "104K", "128K", "256K", "512K"}
_SPECS = {"1", "2", "3", "4", "6", "8"}
_EFFORTS = {"high", "xhigh"}
_DRAFTERS = {"dflash2", "mtp", "off"}
_PREFILLS = {2048, 4096, 6144, 8192}
_KVS = {"int8", "q4_0"}
_FIELDS = {"model", "ctx", "spec", "effort", "fast_iq3"}
_OPT_FIELDS = {"drafter", "prefill", "suffix_draft", "vision", "kv", "alias"}


def _validate(values, model_keys=None):
    if not isinstance(values, dict) or not _FIELDS.issubset(values) or not set(values).issubset(_FIELDS | _OPT_FIELDS):
        return None
    model = values["model"]
    if not isinstance(model, str) or not model or (model_keys is not None and model not in model_keys):
        return None
    if (
        not isinstance(values["ctx"], str)
        or values["ctx"] not in _CONTEXTS
        or not isinstance(values["spec"], str)
        or values["spec"] not in _SPECS
        or not isinstance(values["effort"], str)
        or values["effort"] not in _EFFORTS
        or type(values["fast_iq3"]) is not bool
    ):
        return None
    out = {key: values[key] for key in ("model", "ctx", "spec", "effort", "fast_iq3")}
    drafter = values.get("drafter", "dflash2")
    out["drafter"] = drafter if isinstance(drafter, str) and drafter in _DRAFTERS else "dflash2"
    prefill = values.get("prefill", 6144)
    out["prefill"] = int(prefill) if isinstance(prefill, int) and prefill in _PREFILLS else 6144
    sf = values.get("suffix_draft", 3)
    out["suffix_draft"] = int(sf) if isinstance(sf, int) and 0 <= sf <= 8 else 3
    vis = values.get("vision", True)
    out["vision"] = bool(vis) if isinstance(vis, bool) else True
    kv = values.get("kv", "int8")
    out["kv"] = kv if isinstance(kv, str) and kv in _KVS else "int8"
    alias = values.get("alias", "")
    out["alias"] = alias.strip()[:128] if isinstance(alias, str) else ""
    return out


def load_preferences(root, model_keys):
    """Load preferences, returning {} for invalid, unreadable, or obsolete state."""
    try:
        path = Path(root) / "state" / "manager-prefs.json"
        with path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            return {}
        values = json.loads(raw.decode("utf-8"))
        return _validate(values, set(model_keys)) or {}
    except (OSError, ValueError, TypeError, RecursionError):
        return {}


def save_preferences(root, values):
    """Atomically save only the preference allowlist; filesystem errors are ignored."""
    clean = _validate(values)
    if clean is None:
        return
    path = Path(root) / "state" / "manager-prefs.json"
    temp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(clean, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except OSError:
        pass
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
