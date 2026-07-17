from pathlib import Path
from types import SimpleNamespace

import yaml

from core.utils import find_project_root


PROJECT_ROOT = find_project_root()

with (PROJECT_ROOT / "config.yaml").open("r", encoding="utf-8") as fh:
    _CONFIG = yaml.safe_load(fh) or {}

PATHS = _CONFIG.get("paths", {})
PATHS_NS = SimpleNamespace(**PATHS)

COLUMNS = _CONFIG.get("columns", {})
RAW_COLUMN_NAMES = COLUMNS.get("raw", {})
FEATURE_COLUMN_NAMES = COLUMNS.get("features", {})
SOURCE_RAW_COLUMNS = list(RAW_COLUMN_NAMES.values())
DROPPED_RAW_COLUMNS = [RAW_COLUMN_NAMES["ignore"]]
RAW_COLUMNS = [
    column for column in SOURCE_RAW_COLUMNS if column not in DROPPED_RAW_COLUMNS
]
FEATURE_COLUMNS = list(FEATURE_COLUMN_NAMES.values())
FEATURE_GROUP_KEYS = _CONFIG.get("feature_groups", {})
FEATURE_GROUPS = {
    group_name: [FEATURE_COLUMN_NAMES[key] for key in feature_keys]
    for group_name, feature_keys in FEATURE_GROUP_KEYS.items()
}
OHLCV_COLUMNS = [
    RAW_COLUMN_NAMES["open"],
    RAW_COLUMN_NAMES["high"],
    RAW_COLUMN_NAMES["low"],
    RAW_COLUMN_NAMES["close"],
    RAW_COLUMN_NAMES["volume"],
]

DATA_DIR = (PROJECT_ROOT / PATHS.get("data", "Data")).resolve()
RAW_DIR = (PROJECT_ROOT / PATHS.get("raw", "Data/Raw")).resolve()
CLEANED_DIR = (PROJECT_ROOT / PATHS.get("cleaned", "Data/cleaned")).resolve()
FEATURES_DIR = (PROJECT_ROOT / PATHS.get("features", "Data/features")).resolve()
DATASETS_DIR = (PROJECT_ROOT / PATHS.get("datasets", "Data/datasets")).resolve()
EXPERIMENTS_DIR = (
    PROJECT_ROOT / PATHS.get("experiments", "Data/experiments")
).resolve()
NOTEBOOKS_DIR = (PROJECT_ROOT / PATHS.get("notebooks", ".")).resolve()

EXPERIMENTS_CONFIG = _CONFIG.get("experiments", {})
VALIDATION_CONFIG = EXPERIMENTS_CONFIG.get("validation", {})
VALIDATION_VERSION = int(VALIDATION_CONFIG.get("version", 1))
FORWARD_HORIZONS = tuple(
    int(horizon)
    for horizon in VALIDATION_CONFIG.get("forward_horizons", [1, 16, 96])
)
TEMPORAL_BLOCKS = int(VALIDATION_CONFIG.get("temporal_blocks", 4))
SHORT_RUN_THRESHOLD = int(VALIDATION_CONFIG.get("short_run_threshold", 4))
WALK_FORWARD_CONFIG = VALIDATION_CONFIG.get("walk_forward", {})
WALK_FORWARD_ENABLED = bool(WALK_FORWARD_CONFIG.get("enabled", False))
WALK_FORWARD_SPLITS = int(WALK_FORWARD_CONFIG.get("n_splits", 0))
WALK_FORWARD_VALIDATION_ROWS = int(WALK_FORWARD_CONFIG.get("validation_rows", 0))
WALK_FORWARD_GAP_ROWS = int(WALK_FORWARD_CONFIG.get("gap_rows", 0))
WALK_FORWARD_MIN_TRAIN_ROWS = int(WALK_FORWARD_CONFIG.get("min_train_rows", 0))

SOURCE_RAW_15M_PATH = _CONFIG.get("data", {}).get("source_raw_15m", "")
SOURCE_RAW_15M_FILE = None
if SOURCE_RAW_15M_PATH:
    expanded = SOURCE_RAW_15M_PATH.format(paths=PATHS_NS)
    SOURCE_RAW_15M_FILE = (PROJECT_ROOT / expanded).resolve()

RAW_15M_PATH = _CONFIG.get("data", {}).get("cleaned_15m", "")
RAW_15M_FILE = None
if RAW_15M_PATH:
    expanded = RAW_15M_PATH.format(paths=PATHS_NS)
    RAW_15M_FILE = (PROJECT_ROOT / expanded).resolve()

DATASET_15M_PATH = _CONFIG.get("data", {}).get("dataset_15m", "")
DATASET_15M_FILE = None
if DATASET_15M_PATH:
    expanded = DATASET_15M_PATH.format(paths=PATHS_NS)
    DATASET_15M_FILE = (PROJECT_ROOT / expanded).resolve()
