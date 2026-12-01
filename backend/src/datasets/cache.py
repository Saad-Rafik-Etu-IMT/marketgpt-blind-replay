"""Content-addressed, local cache of development feature values only."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from src.datasets.manifest import frame_fingerprint
from src.features import compute


class FeatureCache:
    def __init__(self, directory: Path, revision: str):
        self.directory, self.revision = directory, revision

    def values(self, canonical, ids, registry, blind):
        key = [
            self.revision,
            np.__version__,
            pd.__version__,
            frame_fingerprint(canonical),
            list(ids),
            registry.fingerprint(ids),
            blind,
        ]
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        path = self.directory / f"{digest}.npz"
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as archive:
                    values = archive["values"]
                    if (
                        archive["identity"].item() == digest
                        and values.dtype == np.float64
                        and values.shape == (len(canonical), len(registry.columns(ids)))
                    ):
                        return values
            except (OSError, ValueError, BadZipFile, EOFError, KeyError):
                pass
        values = compute(canonical, ids, registry, blind=blind).values.to_numpy(
            dtype=np.float64
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.directory, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                np.savez(handle, values=values, identity=np.array(digest))
            except BaseException:
                handle.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return values
