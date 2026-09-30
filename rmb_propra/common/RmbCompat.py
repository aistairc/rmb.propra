"""Compatibility layer for integrating multi-sensor gripper data with robo_manip_baselines (RMB).
Usage: 
    - Call ``apply_rmb_multisensor_patches()`` to access multi-sensor data through RMB's standard API.
"""

from __future__ import annotations

import json
import re
import sys
import types
from collections.abc import Callable

import numpy as np

# ros topic name for the measured tactile/proximity sensor data
MEASURED_FINGER_SENSOR = "measured_finger_sensor"
MEASURED_FORCE_SENSOR = "measured_force_sensor"
MEASURED_SOUND_SENSOR = "measured_sound_sensor"
MEASURED_TACTILE_SENSOR = "measured_tactile_sensor"
MEASURED_TORQUE_SENSOR = "measured_torque_sensor"
MEASURED_PROXIMITY_SENSOR = "measured_proximity_sensor"
MEASURED_FORCE_SENSOR_CHUNK = "measured_force_sensor_chunk"
MEASURED_SOUND_SENSOR_CHUNK = "measured_sound_sensor_chunk"
MEASURED_TACTILE_SENSOR_CHUNK = "measured_tactile_sensor_chunk"
MEASURED_TORQUE_SENSOR_CHUNK = "measured_torque_sensor_chunk"
MEASURED_PROXIMITY_SENSOR_CHUNK = "measured_proximity_sensor_chunk"
MEASURED_FINGER_SENSOR_CHUNK = "measured_finger_sensor_chunk"
MEASURED_FINGER_SENSOR_CHUNK_TIME = "measured_finger_sensor_chunk_time"
MEASURED_FINGER_SENSOR_CHUNK_MASK = "measured_finger_sensor_chunk_mask"
MEASURED_FINGER_SENSOR_CHUNK_SEQ = "measured_finger_sensor_chunk_seq"

_DEFAULT_FINGER_SENSOR_FIELD_SIZES = {
    "force": 3,
    "distance": 6,
}
_TACTILE_SENSOR_INDEX_PATTERN = re.compile(r"^measured_tactile(?:_sensor)?_(\d+)$")
_PROXIMITY_SENSOR_INDEX_PATTERN = re.compile(
    r"^measured_proximity(?:_sensor)?_(\d+)$"
)
_FINGER_SENSOR_INDEX_PATTERN = re.compile(r"^measured_finger_sensor_(\d+)$")
_ADDITIONAL_SENSOR_INDEX_PATTERN = re.compile(
    r"^measured_(?:force|sound|tactile|torque)_sensor_(\d+)$"
)

# The updated sample format records these modalities as independent datasets.
# Keep tactile/proximity mapped to the legacy force/distance fields so existing
# recordings, ROS messages, and checkpoints continue to work unchanged.
_SENSOR_KEY_TO_FIELD = {
    MEASURED_FORCE_SENSOR: "force",
    MEASURED_SOUND_SENSOR: "sound",
    MEASURED_TACTILE_SENSOR: "tactile",
    MEASURED_TORQUE_SENSOR: "torque",
    MEASURED_PROXIMITY_SENSOR: "proximity",
}
_LEGACY_SENSOR_FIELD_ALIASES = {"tactile": "force", "proximity": "distance"}
_PATCHED = False

# Key set per read-only .rmb path; see rmb_keys() in apply_rmb_multisensor_patches().
_RMB_KEYS_CACHE: dict = {}


class _DynamicMeasuredDataKeys(list):
    def __init__(self, values=()):
        super().__init__(values)
        self._patterns = []

    def register(self, key: str) -> None:
        if list.__contains__(self, key):
            return
        super().append(key)

    def register_pattern(self, pattern: re.Pattern[str]) -> None:
        if any(existing.pattern == pattern.pattern for existing in self._patterns):
            return
        self._patterns.append(pattern)

    def __contains__(self, key) -> bool:
        return list.__contains__(self, key) or any(
            pattern.match(key) is not None for pattern in self._patterns
        )


class _MeasuredKeySpec:
    def __init__(
        self,
        *,
        get_dim: Callable[[str, object], int],
        get_measured_data: Callable[[str, object, object], np.ndarray],
        get_rmb_data: Callable[[str, object], np.ndarray] | None = None,
    ) -> None:
        self.get_dim = get_dim
        self.get_measured_data = get_measured_data
        self.get_rmb_data = get_rmb_data


_EXTRA_MEASURED_KEY_SPECS: dict[str, _MeasuredKeySpec] = {}
_PATTERN_MEASURED_KEY_SPECS: list[tuple[re.Pattern[str], _MeasuredKeySpec]] = []


def _register_explicit_measured_key(
    key: str,
    *,
    get_dim: Callable[[str, object], int],
    get_measured_data: Callable[[str, object, object], np.ndarray],
    get_rmb_data: Callable[[str, object], np.ndarray] | None = None,
) -> None:
    _EXTRA_MEASURED_KEY_SPECS[key] = _MeasuredKeySpec(
        get_dim=get_dim,
        get_measured_data=get_measured_data,
        get_rmb_data=get_rmb_data,
    )


def _register_pattern_measured_key(
    pattern: re.Pattern[str],
    *,
    get_dim: Callable[[str, object], int],
    get_measured_data: Callable[[str, object, object], np.ndarray],
    get_rmb_data: Callable[[str, object], np.ndarray] | None = None,
) -> None:
    if any(existing.pattern == pattern.pattern for existing, _ in _PATTERN_MEASURED_KEY_SPECS):
        return

    _PATTERN_MEASURED_KEY_SPECS.append(
        (
            pattern,
            _MeasuredKeySpec(
                get_dim=get_dim,
                get_measured_data=get_measured_data,
                get_rmb_data=get_rmb_data,
            ),
        )
    )


def _ensure_dynamic_measured_data_keys(data_key_cls) -> None:
    if isinstance(data_key_cls.MEASURED_DATA_KEYS, _DynamicMeasuredDataKeys):
        return

    data_key_cls.MEASURED_DATA_KEYS = _DynamicMeasuredDataKeys(
        data_key_cls.MEASURED_DATA_KEYS
    )


def _lookup_measured_key_spec(key: str) -> _MeasuredKeySpec | None:
    if key in _EXTRA_MEASURED_KEY_SPECS:
        return _EXTRA_MEASURED_KEY_SPECS[key]

    for pattern, spec in _PATTERN_MEASURED_KEY_SPECS:
        if pattern.match(key) is not None:
            return spec

    return None


def _parse_sensor_index(key: str, pattern: re.Pattern[str]) -> int:
    match = pattern.match(key)
    if match is None:
        raise ValueError(f"Invalid finger sensor key: {key}")

    sensor_idx = int(match.group(1)) - 1
    if sensor_idx < 0:
        raise ValueError(f"Finger sensor index must be positive: {key}")
    return sensor_idx


def _get_finger_sensor_field_sizes(env) -> dict[str, int]:
    return dict(
        getattr(
            env.unwrapped,
            "finger_sensor_field_sizes",
            _DEFAULT_FINGER_SENSOR_FIELD_SIZES,
        )
    )


def _get_sensor_field_name(key: str, field_sizes: dict[str, int]) -> str:
    """Resolve a measured-data key to its configured ROS field name."""
    field_name = _SENSOR_KEY_TO_FIELD[key]
    if field_name in field_sizes:
        return field_name
    legacy_field_name = _LEGACY_SENSOR_FIELD_ALIASES.get(field_name)
    if legacy_field_name in field_sizes:
        return legacy_field_name
    raise ValueError(
        f"Sensor key '{key}' requires field '{field_name}', but configured fields are "
        f"{list(field_sizes)}."
    )


def _get_finger_sensor_count_from_env(env) -> int:
    return len(getattr(env.unwrapped, "finger_sensor_names", ()))


def _get_finger_sensor_field_sizes_from_rmb_data(rmb_data) -> dict[str, int]:
    field_sizes_attr = rmb_data.attrs.get("finger_sensor_field_sizes")
    if field_sizes_attr is None:
        return dict(_DEFAULT_FINGER_SENSOR_FIELD_SIZES)

    if isinstance(field_sizes_attr, bytes):
        field_sizes_attr = field_sizes_attr.decode("utf-8")
    return json.loads(field_sizes_attr)


def _get_finger_sensor_count_from_rmb_data(rmb_data, field_name: str) -> int:
    field_sizes = _get_finger_sensor_field_sizes_from_rmb_data(rmb_data)
    base_key = (
        MEASURED_TACTILE_SENSOR if field_name == "force" else MEASURED_PROXIMITY_SENSOR
    )
    total_dim = int(np.asarray(rmb_data[base_key][:]).shape[-1])
    field_dim = int(field_sizes[field_name])
    if field_dim <= 0 or total_dim % field_dim != 0:
        raise ValueError(
            f"Failed to infer finger sensor count from '{base_key}'. "
            f"total_dim={total_dim}, field_dim={field_dim}"
        )
    return total_dim // field_dim


def _validate_sensor_idx(sensor_idx: int, sensor_count: int, key: str) -> None:
    if sensor_idx >= sensor_count:
        raise ValueError(
            f"Finger sensor index out of range for '{key}': "
            f"requested={sensor_idx + 1}, available={sensor_count}"
        )


def _slice_sensor_field(data: np.ndarray, sensor_idx: int, field_dim: int) -> np.ndarray:
    start = sensor_idx * field_dim
    end = start + field_dim
    return np.asarray(data[..., start:end], dtype=np.float64)


def _get_tactile_sensor(obs, env) -> np.ndarray:
    getter = getattr(env.unwrapped, "get_tactile_sensor_from_obs")
    return np.asarray(getter(obs), dtype=np.float64)


def _get_proximity_sensor(obs, env) -> np.ndarray:
    getter = getattr(env.unwrapped, "get_proximity_sensor_from_obs")
    return np.asarray(getter(obs), dtype=np.float64)


def _get_sensor_from_obs(key: str, env, obs) -> np.ndarray:
    """Read both new independent modalities and legacy tactile/proximity data."""
    field_sizes = _get_finger_sensor_field_sizes(env)
    field_name = _get_sensor_field_name(key, field_sizes)
    getter = getattr(env.unwrapped, "get_sensor_field_from_obs", None)
    if getter is not None:
        return np.asarray(getter(obs, field_name), dtype=np.float64)
    # This fallback keeps custom environments built against the original API.
    if key == MEASURED_TACTILE_SENSOR:
        return _get_tactile_sensor(obs, env)
    if key == MEASURED_PROXIMITY_SENSOR:
        return _get_proximity_sensor(obs, env)
    raise AttributeError(
        "The environment must implement get_sensor_field_from_obs() to use "
        f"{key}."
    )


def _get_tactile_sensor_key_dim(_key: str, env) -> int:
    return int(getattr(env.unwrapped, "tactile_sensor_dim", 0))


def _get_proximity_sensor_key_dim(_key: str, env) -> int:
    return int(getattr(env.unwrapped, "proximity_sensor_dim", 0))


def _get_sensor_key_dim(key: str, env) -> int:
    field_sizes = _get_finger_sensor_field_sizes(env)
    field_name = _get_sensor_field_name(key, field_sizes)
    return _get_finger_sensor_count_from_env(env) * int(field_sizes[field_name])


def _get_finger_sensor_key_dim(_key: str, env) -> int:
    return int(getattr(env.unwrapped, "finger_sensor_dim", 0))


def _get_finger_sensor_from_obs(_key: str, env, obs) -> np.ndarray:
    return np.concatenate(
        [_get_tactile_sensor(obs, env), _get_proximity_sensor(obs, env)],
        axis=0,
    )


def _get_finger_sensor_from_rmb_data(_key: str, rmb_data) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(rmb_data[MEASURED_TACTILE_SENSOR][:], dtype=np.float64),
            np.asarray(rmb_data[MEASURED_PROXIMITY_SENSOR][:], dtype=np.float64),
        ],
        axis=1,
    )


def _get_indexed_tactile_sensor_dim(_key: str, env) -> int:
    return _get_indexed_additional_sensor_dim(
        f"{MEASURED_TACTILE_SENSOR}_1", env
    )


def _get_indexed_proximity_sensor_dim(_key: str, env) -> int:
    return _get_indexed_additional_sensor_dim(
        f"{MEASURED_PROXIMITY_SENSOR}_1", env
    )


def _get_indexed_finger_sensor_dim(_key: str, env) -> int:
    field_sizes = _get_finger_sensor_field_sizes(env)
    return int(field_sizes["force"] + field_sizes["distance"])


def _get_indexed_additional_sensor_dim(key: str, env) -> int:
    base_key = key.rsplit("_", 1)[0]
    field_sizes = _get_finger_sensor_field_sizes(env)
    return int(field_sizes[_get_sensor_field_name(base_key, field_sizes)])


def _get_indexed_additional_sensor_from_obs(key: str, env, obs) -> np.ndarray:
    sensor_idx = _parse_sensor_index(key, _ADDITIONAL_SENSOR_INDEX_PATTERN)
    field_sizes = _get_finger_sensor_field_sizes(env)
    base_key = key.rsplit("_", 1)[0]
    field_name = _get_sensor_field_name(base_key, field_sizes)
    _validate_sensor_idx(sensor_idx, _get_finger_sensor_count_from_env(env), key)
    return _slice_sensor_field(
        _get_sensor_from_obs(base_key, env, obs), sensor_idx, int(field_sizes[field_name])
    )


def _get_indexed_tactile_sensor_from_obs(key: str, env, obs) -> np.ndarray:
    sensor_idx = _parse_sensor_index(key, _TACTILE_SENSOR_INDEX_PATTERN)
    field_sizes = _get_finger_sensor_field_sizes(env)
    field_name = _get_sensor_field_name(MEASURED_TACTILE_SENSOR, field_sizes)
    _validate_sensor_idx(sensor_idx, _get_finger_sensor_count_from_env(env), key)
    return _slice_sensor_field(
        _get_sensor_from_obs(MEASURED_TACTILE_SENSOR, env, obs),
        sensor_idx,
        int(field_sizes[field_name]),
    )


def _get_indexed_proximity_sensor_from_obs(key: str, env, obs) -> np.ndarray:
    sensor_idx = _parse_sensor_index(key, _PROXIMITY_SENSOR_INDEX_PATTERN)
    field_sizes = _get_finger_sensor_field_sizes(env)
    field_name = _get_sensor_field_name(MEASURED_PROXIMITY_SENSOR, field_sizes)
    _validate_sensor_idx(sensor_idx, _get_finger_sensor_count_from_env(env), key)
    return _slice_sensor_field(
        _get_sensor_from_obs(MEASURED_PROXIMITY_SENSOR, env, obs),
        sensor_idx,
        int(field_sizes[field_name]),
    )


def _get_indexed_finger_sensor_from_obs(key: str, env, obs) -> np.ndarray:
    sensor_idx = _parse_sensor_index(key, _FINGER_SENSOR_INDEX_PATTERN)
    sensor_count = _get_finger_sensor_count_from_env(env)
    _validate_sensor_idx(sensor_idx, sensor_count, key)
    field_sizes = _get_finger_sensor_field_sizes(env)
    tactile = _slice_sensor_field(
        _get_tactile_sensor(obs, env),
        sensor_idx,
        int(field_sizes["force"]),
    )
    proximity = _slice_sensor_field(
        _get_proximity_sensor(obs, env),
        sensor_idx,
        int(field_sizes["distance"]),
    )
    return np.concatenate([tactile, proximity], axis=0)


def _get_indexed_tactile_sensor_from_rmb_data(key: str, rmb_data) -> np.ndarray:
    sensor_idx = _parse_sensor_index(key, _TACTILE_SENSOR_INDEX_PATTERN)
    sensor_count = _get_finger_sensor_count_from_rmb_data(rmb_data, "force")
    _validate_sensor_idx(sensor_idx, sensor_count, key)
    field_dim = int(_get_finger_sensor_field_sizes_from_rmb_data(rmb_data)["force"])
    tactile = np.asarray(rmb_data[MEASURED_TACTILE_SENSOR][:], dtype=np.float64)
    return _slice_sensor_field(tactile, sensor_idx, field_dim)


def _get_indexed_proximity_sensor_from_rmb_data(key: str, rmb_data) -> np.ndarray:
    sensor_idx = _parse_sensor_index(key, _PROXIMITY_SENSOR_INDEX_PATTERN)
    sensor_count = _get_finger_sensor_count_from_rmb_data(rmb_data, "distance")
    _validate_sensor_idx(sensor_idx, sensor_count, key)
    field_dim = int(
        _get_finger_sensor_field_sizes_from_rmb_data(rmb_data)["distance"]
    )
    proximity = np.asarray(rmb_data[MEASURED_PROXIMITY_SENSOR][:], dtype=np.float64)
    return _slice_sensor_field(proximity, sensor_idx, field_dim)


def _get_indexed_finger_sensor_from_rmb_data(key: str, rmb_data) -> np.ndarray:
    sensor_idx = _parse_sensor_index(key, _FINGER_SENSOR_INDEX_PATTERN)
    sensor_count = _get_finger_sensor_count_from_rmb_data(rmb_data, "force")
    _validate_sensor_idx(sensor_idx, sensor_count, key)
    field_sizes = _get_finger_sensor_field_sizes_from_rmb_data(rmb_data)
    tactile = _slice_sensor_field(
        np.asarray(rmb_data[MEASURED_TACTILE_SENSOR][:], dtype=np.float64),
        sensor_idx,
        int(field_sizes["force"]),
    )
    proximity = _slice_sensor_field(
        np.asarray(rmb_data[MEASURED_PROXIMITY_SENSOR][:], dtype=np.float64),
        sensor_idx,
        int(field_sizes["distance"]),
    )
    return np.concatenate([tactile, proximity], axis=1)


def _register_multisensor_measured_keys(data_key_cls) -> None:
    data_key_cls.MEASURED_FINGER_SENSOR = MEASURED_FINGER_SENSOR
    data_key_cls.MEASURED_FORCE_SENSOR = MEASURED_FORCE_SENSOR
    data_key_cls.MEASURED_SOUND_SENSOR = MEASURED_SOUND_SENSOR
    data_key_cls.MEASURED_TACTILE_SENSOR = MEASURED_TACTILE_SENSOR
    data_key_cls.MEASURED_TORQUE_SENSOR = MEASURED_TORQUE_SENSOR
    data_key_cls.MEASURED_PROXIMITY_SENSOR = MEASURED_PROXIMITY_SENSOR

    for key in (
        MEASURED_FINGER_SENSOR,
        MEASURED_FORCE_SENSOR,
        MEASURED_SOUND_SENSOR,
        MEASURED_TACTILE_SENSOR,
        MEASURED_TORQUE_SENSOR,
        MEASURED_PROXIMITY_SENSOR,
    ):
        data_key_cls.MEASURED_DATA_KEYS.register(key)

    for pattern in (
        _TACTILE_SENSOR_INDEX_PATTERN,
        _PROXIMITY_SENSOR_INDEX_PATTERN,
        _FINGER_SENSOR_INDEX_PATTERN,
        _ADDITIONAL_SENSOR_INDEX_PATTERN,
    ):
        data_key_cls.MEASURED_DATA_KEYS.register_pattern(pattern)

    for key in _SENSOR_KEY_TO_FIELD:
        _register_explicit_measured_key(
            key,
            get_dim=_get_sensor_key_dim,
            get_measured_data=_get_sensor_from_obs,
        )
    _register_explicit_measured_key(
        MEASURED_FINGER_SENSOR,
        get_dim=_get_finger_sensor_key_dim,
        get_measured_data=_get_finger_sensor_from_obs,
        get_rmb_data=_get_finger_sensor_from_rmb_data,
    )
    _register_pattern_measured_key(
        _TACTILE_SENSOR_INDEX_PATTERN,
        get_dim=_get_indexed_tactile_sensor_dim,
        get_measured_data=_get_indexed_tactile_sensor_from_obs,
        get_rmb_data=_get_indexed_tactile_sensor_from_rmb_data,
    )
    _register_pattern_measured_key(
        _PROXIMITY_SENSOR_INDEX_PATTERN,
        get_dim=_get_indexed_proximity_sensor_dim,
        get_measured_data=_get_indexed_proximity_sensor_from_obs,
        get_rmb_data=_get_indexed_proximity_sensor_from_rmb_data,
    )
    _register_pattern_measured_key(
        _FINGER_SENSOR_INDEX_PATTERN,
        get_dim=_get_indexed_finger_sensor_dim,
        get_measured_data=_get_indexed_finger_sensor_from_obs,
        get_rmb_data=_get_indexed_finger_sensor_from_rmb_data,
    )
    _register_pattern_measured_key(
        _ADDITIONAL_SENSOR_INDEX_PATTERN,
        get_dim=_get_indexed_additional_sensor_dim,
        get_measured_data=_get_indexed_additional_sensor_from_obs,
    )


def apply_rmb_multisensor_patches() -> None:
    global _PATCHED
    if _PATCHED:
        return

    _install_torchcodec_fallback()

    from robo_manip_baselines.common.data.DataKey import DataKey
    from robo_manip_baselines.common.data.OperationDataMixin import OperationDataMixin
    from robo_manip_baselines.common.data.RmbData import RmbData
    from robo_manip_baselines.common.manager.DataManager import DataManager
    from robo_manip_baselines.common.manager.MotionManager import MotionManager

    _ensure_dynamic_measured_data_keys(DataKey)
    _register_multisensor_measured_keys(DataKey)

    original_get_dim = DataKey.get_dim.__func__
    original_get_command_key = DataKey.get_command_key.__func__
    original_get_measured_data = MotionManager.get_measured_data
    original_record_data = OperationDataMixin.record_data
    original_rmb_getitem = RmbData.__getitem__
    original_rmb_contains = RmbData.__contains__
    original_rmb_keys = RmbData.keys
    original_data_manager_setup_camera_info = DataManager.setup_camera_info

    def get_dim(cls, key, env):
        key_spec = _lookup_measured_key_spec(key)
        if key_spec is not None:
            return key_spec.get_dim(key, env)
        return original_get_dim(cls, key, env)

    def get_command_key(cls, key):
        if _lookup_measured_key_spec(key) is not None:
            raise ValueError(
                f"[{cls.__name__}] No command data key exists for: {key}"
            )
        return original_get_command_key(cls, key)

    def get_measured_data(self, key, obs):
        key_spec = _lookup_measured_key_spec(key)
        if key_spec is not None:
            return key_spec.get_measured_data(key, self.env, obs)
        return original_get_measured_data(self, key, obs)

    def record_data(self):
        original_record_data(self)

        get_chunk_to_save = getattr(
            self.env.unwrapped, "get_finger_sensor_chunk_to_save", None
        )
        if get_chunk_to_save is None:
            return

        for key, value in get_chunk_to_save().items():
            self.data_manager.append_single_data(key, value)

    def _rmb_cached_keys(self):
        """Memoized keys() for a read-only .rmb path, as (ordered tuple, set).

        For the .rmb layout, keys() runs os.listdir() on the episode directory.
        rmb_getitem below consults it on every single key access, so without a
        cache one dataset __getitem__ costs dozens of directory listings. A
        read-only handle is safe to memoize: the episode never changes while
        training reads it. The single-HDF5 layout needs no cache (no listdir).
        """
        cached = _RMB_KEYS_CACHE.get(self.path)
        if cached is None:
            ordered = tuple(original_rmb_keys(self))
            cached = (ordered, frozenset(ordered))
            _RMB_KEYS_CACHE[self.path] = cached
        return cached

    def _rmb_key_set(self):
        if self.is_single_hdf5 or self.mode != "r":
            return original_rmb_keys(self)
        return _rmb_cached_keys(self)[1]

    def rmb_keys(self):
        # Preserve the original ordering: set iteration order depends on per-process
        # string hash seeds, so returning a set here would make key order vary
        # between runs for callers that enumerate (e.g. dump_to_hdf5).
        if self.is_single_hdf5 or self.mode != "r":
            return original_rmb_keys(self)
        return list(_rmb_cached_keys(self)[0])

    def rmb_getitem(self, key):
        if key in _rmb_key_set(self):
            return original_rmb_getitem(self, key)

        key_spec = _lookup_measured_key_spec(key)
        if key_spec is None or key_spec.get_rmb_data is None:
            return original_rmb_getitem(self, key)

        return key_spec.get_rmb_data(key, self)

    def rmb_contains(self, key):
        if key in _rmb_key_set(self):
            return True

        key_spec = _lookup_measured_key_spec(key)
        return key_spec is not None and key_spec.get_rmb_data is not None

    def setup_camera_info(self):
        original_data_manager_setup_camera_info(self)

        finger_sensor_names = getattr(self.env.unwrapped, "finger_sensor_names", None)
        finger_sensor_field_sizes = getattr(
            self.env.unwrapped,
            "finger_sensor_field_sizes",
            None,
        )
        if finger_sensor_names is not None:
            self.meta_data["finger_sensor_names"] = json.dumps(list(finger_sensor_names))
        if finger_sensor_field_sizes is not None:
            self.meta_data["finger_sensor_field_sizes"] = json.dumps(
                dict(finger_sensor_field_sizes)
            )

    DataKey.get_dim = classmethod(get_dim)
    DataKey.get_command_key = classmethod(get_command_key)
    MotionManager.get_measured_data = get_measured_data
    OperationDataMixin.record_data = record_data
    RmbData.keys = rmb_keys
    RmbData.__getitem__ = rmb_getitem
    RmbData.__contains__ = rmb_contains
    DataManager.setup_camera_info = setup_camera_info
    _PATCHED = True


# To avoid the following error, tempolarily add the minimum fallback
# Could not load libtorchcodec. Likely causes:
#           1. FFmpeg is not properly installed in your environment. We support
#              versions 4, 5, 6, 7, and 8, and we attempt to load libtorchcodec
#              for each of those versions. Errors for versions not installed on
#              your system are expected; only the error for your installed FFmpeg
#              version is relevant. On Windows, ensure you've installed the
#              "full-shared" version which ships DLLs.
#           2. The PyTorch version (2.11.0+cu130) is not compatible with
#              this version of TorchCodec. Refer to the version compatibility
#              table:
#              https://github.com/pytorch/torchcodec?tab=readme-ov-file#installing-torchcodec.
def _install_torchcodec_fallback() -> None:
    if "torchcodec" in sys.modules:
        return

    try:
        import torchcodec  # noqa: F401
    except Exception:
        import torch
        import videoio

        class _VideoMetadata:
            def __init__(self, frames):
                self.num_frames = len(frames)
                self.height = int(frames.shape[1])
                self.width = int(frames.shape[2])

        class _VideoDecoder:
            def __init__(self, path, dimension_order=None):
                self.path = path
                self.dimension_order = dimension_order
                self._frames = None
                self.metadata = _VideoMetadata(self._load_frames())

            def _load_frames(self):
                if self._frames is not None:
                    return self._frames

                try:
                    self._frames = videoio.videoread(self.path)
                except Exception:
                    self._frames = videoio.uint16read(self.path)
                return self._frames

            def __getitem__(self, idx):
                return torch.as_tensor(self._load_frames()[idx])

        torchcodec_stub = types.ModuleType("torchcodec")
        torchcodec_stub.decoders = types.SimpleNamespace(VideoDecoder=_VideoDecoder)
        sys.modules["torchcodec"] = torchcodec_stub
