"""Load only the verified model file from a user-provided upstream checkout."""

import hashlib
import json
import sys
import types
from pathlib import Path

PINS = json.loads(Path(__file__).with_name("sources.json").read_text())
# The pinned Eadro constructor passes two dropout options via keyword arguments.
EADRO_FIXES = [
    ('dilation=2, dev="cpu"):', 'dilation=2, dev="cpu", **kwargs):'),
    ("dropout=trace_dropout)", "dropout=kwargs.get('trace_dropout', 0.0))"),
    ("dropout=metric_dropout)", "dropout=kwargs.get('metric_dropout', 0.0))"),
]


def load_author_module(name, external):
    pin = PINS[name]
    path = Path(external) / name / pin["file"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Expected {path}. See README for commit {pin['commit']}."
        )
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError(f"Unexpected {path}. Check out {pin['commit']}.")
    text = raw.decode("utf-8")
    if name == "eadro":
        for old, new in EADRO_FIXES:
            if text.count(old) != 1:
                raise ValueError("Incompatible Eadro source")
            text = text.replace(old, new)
    key = "_microservice_prediction_" + name
    if key not in sys.modules:
        module = types.ModuleType(key)
        module.__file__ = str(path)
        sys.modules[key] = module
        try:
            exec(compile(text, str(path), "exec"), module.__dict__)  # noqa: S102 - pinned SHA-256 checked above
        except BaseException:
            sys.modules.pop(key, None)
            raise
    return sys.modules[key]
