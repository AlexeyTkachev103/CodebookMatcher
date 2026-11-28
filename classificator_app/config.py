from __future__ import annotations
import os
from pathlib import Path
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None
ROOT = Path(__file__).resolve().parents[1]


def load_env():
    if load_dotenv:
        load_dotenv(ROOT/'.env', override=False)


load_env()

def get_data_dir() -> Path:
    return Path(os.environ.get('CLASSIFICATOR_DATA_DIR', ROOT / 'data'))


# Default reference files live inside the project data dir so the app is portable.
_REFERENCE_DIR = get_data_dir() / 'references'
REFERENCE_CLASSIFICATOR = Path(
    os.environ.get('REFERENCE_CLASSIFICATOR', _REFERENCE_DIR / 'classificator.xlsx')
)
_reference_training_env = os.environ.get('REFERENCE_TRAINING')
if _reference_training_env:
    REFERENCE_TRAINING = [Path(p) for p in _reference_training_env.split(os.pathsep) if p]
else:
    REFERENCE_TRAINING = [
        _REFERENCE_DIR / 'training_dataset_1.xlsx',
        _REFERENCE_DIR / 'training_dataset_2.xlsx',
    ]


def get_upload_dir() -> Path:
    return get_data_dir() / 'uploads'


def get_result_dir() -> Path:
    return get_data_dir() / 'results'


# Dynamic path accessors (module-level DATA_DIR/UPLOAD_DIR/RESULT_DIR are not
# defined as static attributes so that module __getattr__ re-reads the env on
# every access, enabling test isolation via monkeypatch.setenv('CLASSIFICATOR_DATA_DIR', ...).


def ensure_dirs():
    for p in (get_upload_dir(), get_result_dir()):
        p.mkdir(parents=True, exist_ok=True)


def __getattr__(name: str):
    """Re-read dynamic paths so tests that monkeypatch CLASSIFICATOR_DATA_DIR take effect."""
    if name == 'DATA_DIR':
        return get_data_dir()
    if name == 'UPLOAD_DIR':
        return get_upload_dir()
    if name == 'RESULT_DIR':
        return get_result_dir()
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')