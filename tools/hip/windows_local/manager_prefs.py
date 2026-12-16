"""Validated persistence for the Windows model manager's last ready settings."""

import json
import os
import tempfile
from pathlib import Path

_CONTEXTS = {"32K", "64K", "96K", "104K", "128K", "256K"}
_SPECS = {"1", "2", "3", "4"}
_EFFORTS = {"high", "xhigh"}
_FIELDS = {"model", "ctx", "spec", "effort", "fast_iq3"}


def _validate(values, model_keys=None):
    if not isinstance(values, dict) or set(values) != _FIELDS:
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
    return {key: values[key] for key in ("model", "ctx", "spec", "effort", "fast_iq3")}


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
