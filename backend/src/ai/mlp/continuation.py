"""Portable, epoch-boundary NumPy training state. No pickled Python objects."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


class EpochStore:
    def __init__(self, path: Path, identity: str):
        self.path, self.identity = path, identity

    def save(self, metadata: dict, **groups):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"{group}/{name}": value
            for group, values in groups.items()
            for name, value in values.items()
        }
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                np.savez(
                    handle,
                    metadata=np.array(
                        json.dumps({**metadata, "identity": self.identity})
                    ),
                    **arrays,
                )
            except BaseException:
                handle.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            tmp.replace(self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def restore(self):
        if not self.path.exists():
            return None
        with np.load(self.path, allow_pickle=False) as archive:
            meta = json.loads(archive["metadata"].item())
            if meta["identity"] != self.identity:
                raise ValueError(
                    "Epoch checkpoint belongs to a different training protocol"
                )
            groups = {}
            for key in archive.files:
                if key != "metadata":
                    group, name = key.split("/", 1)
                    groups.setdefault(group, {})[name] = archive[key]
        return meta, groups
