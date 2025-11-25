import gzip
import pickle
from typing import Any

# Artifacts are loaded at startup
artifacts: Any = None

def load_artifacts_from_path(path: str) -> None:
    """
    Load artifacts from the given gzip-pickled path into the global state.

    Args:
        path (str): path to the artifacts file.
    """
    global artifacts
    try:
        with gzip.open(path, "rb") as f:
            artifacts_obj = pickle.load(f)
        artifacts = artifacts_obj
    except Exception as e:
        artifacts = None
        raise e


def get_artifacts() -> Any:
    """
    Get the currently loaded artifacts.

    Returns:
        dict: The loaded artifacts or None if not loaded.
    """
    global artifacts
    return artifacts