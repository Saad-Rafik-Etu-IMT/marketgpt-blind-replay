"""Cross-process writer coordination on the local campaign filesystem."""

import sqlite3
from contextlib import contextmanager


@contextmanager
def writer_lock(path, timeout=30):
    # SQLite uses native OS locks on Windows and POSIX and releases them on crash.
    db = sqlite3.connect(path, timeout=timeout)
    try:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc):
                raise
            raise BlockingIOError(
                "Another process is writing this campaign artifact"
            ) from exc
        yield
    finally:
        db.close()
