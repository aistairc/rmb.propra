import cv2
import matplotlib.pylab as plt
import numpy as np
import torch
from robo_manip_baselines.common import DataKey
from robo_manip_baselines.common import RolloutBase, denormalize_data
from robo_manip_baselines.common.utils.DataUtils import normalize_data

from rmb_propra.common.RmbCompat import (
    MEASURED_FORCE_SENSOR,
    MEASURED_PROXIMITY_SENSOR,
    MEASURED_SOUND_SENSOR,
    MEASURED_TACTILE_SENSOR,
    MEASURED_TORQUE_SENSOR,
)

from ...models.ImageEncoder import normalize_rgb_tensor
from .SensorComponents import _extract_valid_sensor_chunk_history
from .FingertipSensorPolicy import (
    build_fingertip_sensor_policy_from_meta_info,
    get_sensor_meta_info,
)

# Mapping from policy-side sensor keys to the ROS finger-sensor field name used
# inside the FingerSensorSubscriber ring buffer. Keys not in this mapping cannot
# be reconstructed from the ROS ring buffer at inference time.
_SENSOR_KEY_TO_FINGER_FIELD = {
    MEASURED_FORCE_SENSOR: "force",
    MEASURED_SOUND_SENSOR: "sound",
    MEASURED_TACTILE_SENSOR: "force",
    MEASURED_TORQUE_SENSOR: "torque",
    MEASURED_PROXIMITY_SENSOR: "distance",
}


class RolloutFingertipSensorPolicy(RolloutBase):
    require_task_desc = False

    def set_additional_args(self, parser):
        parser.add_argument(
            "--task_desc",
            type=str,
            default="",
            help="task description used only when the checkpoint is language-conditioned",
        )
        parser.add_argument(
            "--sensor_history_source",
            type=str,
            choices=["step", "ros_buffer"],
            default="step",
            help=(
                "How to assemble the sensor history fed to the policy at "
                "inference time. 'step' (default, backward-compatible): take "
                "the latest obs at each policy step and slide a buffer of "
                "length sensor_chunk_size. 'ros_buffer': use the high-frequency "
                "ROS ring buffer (same as training data) by extracting the "
                "most recent sensor_chunk_size valid samples per policy step. "
                "'ros_buffer' is only supported for sensor keys that map to a "
                "finger sensor ROS field."
            ),
        )

    def setup_policy(self):
        self.policy = build_fingertip_sensor_policy_from_meta_info(self.model_meta_info)
        self.language_conditioned = self.model_meta_info["policy"].get(
            "language_conditioned", True
        )
        self.require_task_desc = self.language_conditioned
        self.print_policy_info()
        print(f"  - language conditioned: {self.language_conditioned}")
        if self.language_conditioned:
            print(f"  - text encoder: {self.model_meta_info['policy']['text_encoder_name']}")
        print(
            "  - diffusion steps: "
            f"train {self.model_meta_info['policy']['train_diffusion_steps']}, "
            f"eval {self.model_meta_info['policy']['eval_diffusion_steps']}"
        )
        print("  - image tokenizer: ResNet-18")
        print(
            f"  - image size: {self.model_meta_info['data']['image_size']}, "
            f"obs steps: {self.model_meta_info['data']['n_obs_steps']}, "
            f"action steps: {self.model_meta_info['data']['n_action_steps']}"
        )
        self.load_ckpt()
        self.text_encoder = None
        if self.language_conditioned:
            from sentence_transformers import SentenceTransformer

            if self.args.task_desc == "":
                raise ValueError(
                    "task_desc is required for language-conditioned checkpoints."
                )
            self.text_encoder = SentenceTransformer(
                self.model_meta_info["policy"]["text_encoder_name"]
            )
        self.task_text_emb_map = {}

    def setup_plot(self):
        fig_ax = plt.subplots(
            2,
            len(self.camera_names),
            figsize=(13.5, 6.0),
            dpi=60,
            squeeze=False,
            constrained_layout=True,
        )
        super().setup_plot(fig_ax)

    def reset_variables(self):
        super().reset_variables()
        self.images_buf = None
        self.state_buf = None
        self.sensor_buf = None
        self.policy_action_buf = None
        self.task_text_emb_map = {}

    def preprocess_policy_image(self, image):
        image = cv2.resize(image, tuple(self.model_meta_info["data"]["image_size"]))
        image = np.moveaxis(image, -1, -3)
        image = torch.tensor(image, dtype=torch.uint8)
        image = self.image_transforms(image)
        return normalize_rgb_tensor(image)

    def update_images_buf(self):
        images = [
            self.preprocess_policy_image(self.info["rgb_images"][camera_name])
            for camera_name in self.camera_names
        ]

        n_obs_steps = self.model_meta_info["data"]["n_obs_steps"]
        if self.images_buf is None:
            self.images_buf = [[image for _ in range(n_obs_steps)] for image in images]
            return

        for single_camera_buf, image in zip(self.images_buf, images):
            single_camera_buf.pop(0)
            single_camera_buf.append(image)

    def get_image_history(self):
        return [
            torch.stack(single_camera_buf, dim=0)[torch.newaxis].to(self.device)
            for single_camera_buf in self.images_buf
        ]

    def update_state_buf(self):
        if len(self.state_keys) == 0:
            return

        state = self.get_state()[0]
        n_obs_steps = self.model_meta_info["data"]["n_obs_steps"]
        if self.state_buf is None:
            self.state_buf = [state.clone() for _ in range(n_obs_steps)]
            return

        self.state_buf.pop(0)
        self.state_buf.append(state)

    def get_state_history(self):
        if self.state_buf is None:
            raise RuntimeError("state history is not initialized")
        return torch.stack(self.state_buf, dim=0)[torch.newaxis]

    def update_sensor_buf(self):
        sensor_meta = get_sensor_meta_info(self.model_meta_info)
        sensor_keys = sensor_meta.get("keys", [])
        if len(sensor_keys) == 0:
            return

        sensor_chunk_size = self.model_meta_info["data"]["sensor_chunk_size"]
        history_source = getattr(self.args, "sensor_history_source", "step")

        if history_source == "ros_buffer":
            self.sensor_buf = self._build_sensor_buf_from_ros_buffer(
                sensor_keys, sensor_meta, sensor_chunk_size
            )
            return

        if len(sensor_meta.get("per_key", {})) > 0:
            sensor = {
                sensor_key: torch.tensor(
                    normalize_data(
                        self.motion_manager.get_data(sensor_key, self.obs),
                        sensor_meta["per_key"][sensor_key],
                    ),
                    dtype=torch.float32,
                ).to(self.device)
                for sensor_key in sensor_keys
            }
        else:
            sensor = np.concatenate(
                [
                    self.motion_manager.get_data(sensor_key, self.obs)
                    for sensor_key in sensor_keys
                ]
            )
            sensor = normalize_data(sensor, sensor_meta)
            sensor = torch.tensor(sensor, dtype=torch.float32).to(self.device)

        if self.sensor_buf is None:
            if isinstance(sensor, dict):
                self.sensor_buf = {
                    sensor_key: [value.clone() for _ in range(sensor_chunk_size)]
                    for sensor_key, value in sensor.items()
                }
            else:
                self.sensor_buf = [sensor.clone() for _ in range(sensor_chunk_size)]
            return

        if isinstance(sensor, dict):
            for sensor_key, value in sensor.items():
                self.sensor_buf[sensor_key].pop(0)
                self.sensor_buf[sensor_key].append(value)
        else:
            self.sensor_buf.pop(0)
            self.sensor_buf.append(sensor)

    # TODO: ROS ring bufferからの履歴取得に対応させる. デフォルトは、stepごとのobsからスライドウィンドウで履歴を作る方式のみ対応.
    def _build_sensor_buf_from_ros_buffer(
        self, sensor_keys, sensor_meta, sensor_chunk_size
    ):
        env = self.env.unwrapped
        if not hasattr(env, "finger_sensor_subscriber"):
            raise RuntimeError(
                "sensor_history_source='ros_buffer' requires a finger sensor "
                "subscriber on the environment."
            )
        if len(sensor_meta.get("per_key", {})) == 0:
            raise RuntimeError(
                "sensor_history_source='ros_buffer' requires per-key sensor "
                "meta info; legacy single-sensor checkpoints are not supported."
            )

        subscriber = env.finger_sensor_subscriber
        sensor_names = list(env.finger_sensor_names)
        field_sizes = env.finger_sensor_field_sizes

        cached_events = {
            sensor_name: subscriber.get_buffer_events(sensor_name)
            for sensor_name in sensor_names
        }

        history_by_key = {}
        for sensor_key in sensor_keys:
            field_name = _SENSOR_KEY_TO_FINGER_FIELD.get(sensor_key)
            if field_name is None:
                raise ValueError(
                    f"sensor_history_source='ros_buffer' does not support "
                    f"sensor_key={sensor_key!r}. Supported keys: "
                    f"{list(_SENSOR_KEY_TO_FINGER_FIELD.keys())}."
                )
            # tactile/proximity retain their original aliases when the ROS
            # message exposes force/distance.  New messages may expose the
            # tactile/proximity fields directly.
            preferred_field = {
                MEASURED_TACTILE_SENSOR: "tactile",
                MEASURED_PROXIMITY_SENSOR: "proximity",
            }.get(sensor_key)
            if preferred_field in field_sizes:
                field_name = preferred_field
            elif field_name not in field_sizes:
                field_name = {"force": "tactile", "distance": "proximity"}.get(
                    field_name, field_name
                )
            if field_name not in field_sizes:
                raise ValueError(
                    f"ROS field '{field_name}' required by {sensor_key!r} is not configured. "
                    f"Available fields: {list(field_sizes)}."
                )
            field_dim = int(field_sizes[field_name])

            chunk_values = np.zeros(
                (len(sensor_names), sensor_chunk_size, field_dim),
                dtype=np.float64,
            )
            chunk_mask = np.zeros(
                (len(sensor_names), sensor_chunk_size), dtype=bool
            )
            chunk_seq = np.full(
                (len(sensor_names), sensor_chunk_size), -1, dtype=np.int64
            )

            for sensor_idx, sensor_name in enumerate(sensor_names):
                events = cached_events[sensor_name][-sensor_chunk_size:]
                for event_idx, event in enumerate(events):
                    chunk_values[sensor_idx, event_idx] = event[field_name]
                    chunk_mask[sensor_idx, event_idx] = True
                    chunk_seq[sensor_idx, event_idx] = event["seq"]

            history = _extract_valid_sensor_chunk_history(
                chunk_values,
                chunk_size=sensor_chunk_size,
                chunk_mask=chunk_mask,
                chunk_seq=chunk_seq,
            )
            history = normalize_data(
                history, sensor_meta["per_key"][sensor_key]
            )
            history_by_key[sensor_key] = torch.tensor(
                history, dtype=torch.float32
            ).to(self.device)

        return history_by_key

    def get_sensor_history(self):
        if self.sensor_buf is None:
            raise RuntimeError("sensor history is not initialized")
        if isinstance(self.sensor_buf, dict):
            return {
                sensor_key: (
                    torch.stack(value, dim=0)[torch.newaxis]
                    if isinstance(value, list)
                    else value[torch.newaxis]
                )
                for sensor_key, value in self.sensor_buf.items()
            }
        return torch.stack(self.sensor_buf, dim=0)[torch.newaxis]

    def infer_policy(self):
        self.update_images_buf()
        self.update_state_buf()
        self.update_sensor_buf()

        if self.policy_action_buf is None or len(self.policy_action_buf) == 0:
            input_data = {}
            if len(self.state_keys) > 0:
                input_data["state"] = self.get_state_history()
            if len(get_sensor_meta_info(self.model_meta_info).get("keys", [])) > 0:
                input_data["sensor"] = self.get_sensor_history()
            if self.language_conditioned:
                input_data["task_emb"] = self.get_task_emb(self.args.task_desc).to(
                    self.device
                )
            for camera_name, image_history in zip(
                self.camera_names, self.get_image_history()
            ):
                input_data[DataKey.get_rgb_image_key(camera_name)] = image_history
            action_chunk = self.policy.predict_action(input_data)["action"][0]
            self.policy_action_buf = list(
                action_chunk.detach().cpu().numpy().astype(np.float64)
            )

        self.policy_action = denormalize_data(
            self.policy_action_buf.pop(0), self.model_meta_info["action"]
        )
        self.policy_action_list = np.concatenate(
            [self.policy_action_list, self.policy_action[np.newaxis]]
        )

    def get_task_emb(self, task_text):
        if task_text not in self.task_text_emb_map:
            self.task_text_emb_map[task_text] = self.text_encoder.encode(
                [task_text], convert_to_tensor=True, device="cpu"
            )
        return self.task_text_emb_map[task_text]

    def draw_plot(self):
        for _ax in np.ravel(self.ax):
            _ax.cla()
            _ax.axis("off")

        self.plot_images(self.ax[0, 0 : len(self.camera_names)])
        self.plot_action(self.ax[1, 0])

        self.canvas.draw()
        cv2.imshow(
            self.policy_name,
            cv2.cvtColor(np.asarray(self.canvas.buffer_rgba()), cv2.COLOR_RGB2BGR),
        )

