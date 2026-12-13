"""Load pinned author modules without changing their on-disk snapshots."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

BASE = Path("external")
PINS = json.loads(Path(__file__).with_name("sources.json").read_text())


def configure(directory):
    """Select the checkout root once before constructing a model."""
    global BASE
    BASE = Path(directory).resolve()


def checked_source(repo, relative):
    """Compile only allowlisted files, using the exact bytes whose digest matched."""
    pin = PINS[repo]
    expected = pin["files"][relative]
    path = BASE / repo / relative
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected source {path}. Expected {pin['commit']}.")
    return raw.decode("utf-8")


def verify_sources(repo):
    for name in PINS[repo]["files"]:
        checked_source(repo, name)


PATCHES = {
    "art": [
        (
            "dim_feedforward=in_dim*2,",
            "dim_feedforward=in_dim*2,\n            batch_first=True,",
        ),
        ("self.convs = []", "self.convs = nn.ModuleList()"),
        (
            "h = h.view(-1, channel_dim, instance_num)",
            "h = h.reshape(-1, channel_dim, instance_num)",
        ),
        (
            "h = h.permute(0,2,1).view(bacth_size, series_len, instance_num, channel_dim)",
            "h = h.permute(0,2,1).reshape(bacth_size, series_len, instance_num, channel_dim)",
        ),
    ],
}


def load_author_module(repo: str, relative: str, *, patch: bool = False):
    """Isolate module names; never run an author's experiment entry on import."""
    verify_sources(repo)
    key = (
        "_nextminute_author_"
        + repo
        + "_"
        + relative.replace("/", "_").replace(".", "_")
    )
    key += "_patched_v1" if patch else "_raw"
    if key in sys.modules:
        return sys.modules[key]
    path = BASE / repo / relative
    source = checked_source(repo, relative)
    if patch:
        for before, after in PATCHES.get(repo, []):
            if source.count(before) != 1:
                raise RuntimeError(
                    f"Compatibility patch no longer applies exactly once: {repo}: {before}"
                )
            source = source.replace(before, after)
    module = types.ModuleType(key)
    module.__file__ = str(path)
    sys.modules[key] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102 - checked_source verifies the pinned file
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return module
