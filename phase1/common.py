"""Configuration and atomic artifact writes for the pilot."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def read_config():
    return json.loads(Path(__file__).with_name("pilot.json").read_text())


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temp = Path(output.name)
        try:
            yield output
            output.flush()
            os.fsync(output.fileno())
            output.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def atomic_json(path, value):
    with atomic_file(path) as output:
        output.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def atomic_npz(path, **values):
    with atomic_file(path) as output:
        np.savez_compressed(output, **values)
