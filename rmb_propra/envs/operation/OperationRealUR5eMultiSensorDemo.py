import cv2
import gymnasium as gym
import numpy as np

from robo_manip_baselines.common import GraspPhaseBase


class GraspPhase(GraspPhaseBase):
    def set_target(self):
        self.gripper_joint_pos = np.array([0.0])
        self.duration = 0.5  # [s]


class OperationRealUR5eMultiSensorDemo:
    # Constants for finger sensor panel visualization
    FINGER_SENSOR_WINDOW_NAME = "finger_sensor"
    FINGER_SENSOR_TACTILE_SCALE_DEFAULT = 10.0
    FINGER_SENSOR_DISTANCE_SCALE_DEFAULT = 10.0
    FINGER_SENSOR_CELL_SIZE = 46
    FINGER_SENSOR_CLUSTER_DX = 54
    FINGER_SENSOR_CLUSTER_DY = 72
    FINGER_SENSOR_BLOCK_WIDTH = 404
    FINGER_SENSOR_BLOCK_GAP = 28
    FINGER_SENSOR_PANEL_HEIGHT = 324
    FINGER_SENSOR_MARGIN = 20
    FINGER_SENSOR_PANEL_BG = (246, 246, 246)
    FINGER_SENSOR_FRAME_COLOR = (135, 135, 135)
    FINGER_SENSOR_TEXT_COLOR = (32, 32, 32)
    FINGER_SENSOR_LAYOUTS = {
        "tactile": {
            "anchor": (24, 96),
            "color": (80, 120, 235),
            "slots": ("T2", "T0", "T1"),
            "title": "TACTILE",
        },
        "proximity": {
            "anchor": (210, 96),
            "color": (70, 175, 90),
            "slots": ("P3", "P5", "P4", "P2", "P1", "P0"),
            "title": "PROXIMITY",
        },
    }

    def __init__(
        self,
        robot_ip,
        camera_ids=None,
        gelsight_ids=None,
        pointcloud_camera_ids=None,
        sanwa_keyboard_ids=None,
        finger_sensor_topics=None,
        finger_sensor_message_type="finger_sensor_ros_msgs/msg/ForceAndDistanceData",
        finger_sensor_fields=None,
        finger_sensor_field_sizes=None,
        finger_sensor_qos_depth=10,
        finger_sensor_ring_buffer_size=100,
        finger_sensor_save_chunk_size=100,
        finger_sensor_timeout_sec=2.0,
        finger_sensor_required=True,
    ):
        self.robot_ip = robot_ip
        self.camera_ids = camera_ids
        self.gelsight_ids = gelsight_ids
        self.pointcloud_camera_ids = pointcloud_camera_ids
        self.sanwa_keyboard_ids = sanwa_keyboard_ids
        self.finger_sensor_topics = finger_sensor_topics
        self.finger_sensor_message_type = finger_sensor_message_type
        self.finger_sensor_fields = finger_sensor_fields
        self.finger_sensor_field_sizes = finger_sensor_field_sizes
        self.finger_sensor_qos_depth = finger_sensor_qos_depth
        self.finger_sensor_ring_buffer_size = finger_sensor_ring_buffer_size
        self.finger_sensor_save_chunk_size = finger_sensor_save_chunk_size
        self.finger_sensor_timeout_sec = finger_sensor_timeout_sec
        self.finger_sensor_required = finger_sensor_required
        super().__init__()

    def setup_env(self, render_mode="human"):
        self.env = gym.make(
            "rmb_propra/RealUR5eMultiSensorDemoEnv-v0",
            robot_ip=self.robot_ip,
            camera_ids=self.camera_ids,
            gelsight_ids=self.gelsight_ids,
            pointcloud_camera_ids=self.pointcloud_camera_ids,
            sanwa_keyboard_ids=self.sanwa_keyboard_ids,
            finger_sensor_topics=self.finger_sensor_topics,
            finger_sensor_message_type=self.finger_sensor_message_type,
            finger_sensor_fields=self.finger_sensor_fields,
            finger_sensor_field_sizes=self.finger_sensor_field_sizes,
            finger_sensor_qos_depth=self.finger_sensor_qos_depth,
            finger_sensor_ring_buffer_size=self.finger_sensor_ring_buffer_size,
            finger_sensor_save_chunk_size=self.finger_sensor_save_chunk_size,
            finger_sensor_timeout_sec=self.finger_sensor_timeout_sec,
            finger_sensor_required=self.finger_sensor_required,
        )

    def get_pre_motion_phases(self):
        return [GraspPhase(self)]

    def draw_image(self):
        super().draw_image()
        finger_sensor_panel = self._make_finger_sensor_panel()
        cv2.namedWindow(
            self.FINGER_SENSOR_WINDOW_NAME,
            flags=(cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL),
        )
        cv2.resizeWindow(
            self.FINGER_SENSOR_WINDOW_NAME,
            finger_sensor_panel.shape[1],
            finger_sensor_panel.shape[0],
        )
        cv2.imshow(self.FINGER_SENSOR_WINDOW_NAME, finger_sensor_panel)

    def _put_text(
        self, image, text, x, y, *, scale=0.5, color=(40, 40, 40), thickness=1
    ):
        cv2.putText(
            image,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _mix_color(self, value, scale, color):
        ratio = 0.0 if scale <= 0.0 else float(np.clip(value / scale, 0.0, 1.0))
        base = np.array(self.FINGER_SENSOR_PANEL_BG, dtype=np.float64)
        mixed = np.round(base * (1.0 - ratio) + np.array(color) * ratio)
        return tuple(mixed.astype(np.uint8).tolist())

    def _put_centered_text(
        self, image, text, center_x, baseline_y, *, scale, color, thickness=1
    ):
        (text_w, _), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        self._put_text(
            image,
            text,
            int(center_x - text_w / 2),
            baseline_y,
            scale=scale,
            color=color,
            thickness=thickness,
        )

    def _draw_sensor_cell(self, image, x, y, value, scale, fill_color, label):
        cell = self.FINGER_SENSOR_CELL_SIZE
        center = (x + cell // 2, y + cell // 2)
        radius = cell // 2
        cv2.circle(
            image,
            center,
            radius,
            self._mix_color(value, scale, fill_color),
            -1,
        )
        cv2.circle(image, center, radius, self.FINGER_SENSOR_FRAME_COLOR, 1)
        self._put_centered_text(
            image,
            label,
            center[0],
            y + 14,
            scale=0.27,
            color=(82, 82, 82),
        )
        self._put_centered_text(
            image,
            f"{value:.2f}",
            center[0],
            y + 31,
            scale=0.31,
            color=self.FINGER_SENSOR_TEXT_COLOR,
        )

    def _cluster_points(self, kind):
        dx = self.FINGER_SENSOR_CLUSTER_DX
        dy = self.FINGER_SENSOR_CLUSTER_DY
        if kind == "tactile":
            return [(0, 0), (2 * dx, 0), (dx, 2 * dy)]
        return [
            (0, 0),
            (dx, 0),
            (2 * dx, 0),
            (dx // 2, dy),
            (3 * dx // 2, dy),
            (dx, 2 * dy),
        ]

    def _cluster_frame(self, anchor_x, anchor_y):
        cell = self.FINGER_SENSOR_CELL_SIZE
        dx = self.FINGER_SENSOR_CLUSTER_DX
        dy = self.FINGER_SENSOR_CLUSTER_DY
        return np.array(
            [
                [anchor_x - 14, anchor_y - 12],
                [anchor_x + 2 * dx + cell + 14, anchor_y - 12],
                [anchor_x + dx + cell // 2, anchor_y + 2 * dy + cell + 16],
            ],
            dtype=np.int32,
        )

    def _draw_sensor_cluster(
        self,
        image,
        kind,
        anchor_x,
        anchor_y,
        values,
        scale,
        fill_color,
        slots,
    ):
        frame = self._cluster_frame(anchor_x, anchor_y)
        title = self.FINGER_SENSOR_LAYOUTS[kind]["title"]
        self._put_text(
            image,
            title,
            anchor_x - 2,
            anchor_y - 18,
            scale=0.34,
            color=(95, 95, 95),
        )
        cv2.polylines(
            image,
            [frame],
            isClosed=True,
            color=self.FINGER_SENSOR_FRAME_COLOR,
            thickness=2,
        )
        for slot, (px, py) in zip(slots, self._cluster_points(kind)):
            value = float(values[int(slot[1:])])
            self._draw_sensor_cell(
                image,
                anchor_x + px,
                anchor_y + py,
                value,
                scale,
                fill_color,
                slot,
            )

    def _sensor_scale(self, values, default):
        clipped = np.clip(values, 0.0, None)
        return max(default, float(np.max(clipped)) if clipped.size else 0.0)

    def _panel_width(self, sensor_count):
        return (
            self.FINGER_SENSOR_MARGIN * 2
            + sensor_count * self.FINGER_SENSOR_BLOCK_WIDTH
            + max(0, sensor_count - 1) * self.FINGER_SENSOR_BLOCK_GAP
        )

    def _make_finger_sensor_panel(self):
        env = self.env.unwrapped
        sensor_count = len(env.finger_sensor_names)
        sensor_values = {
            "tactile": np.asarray(self.obs["tactile_sensor"], dtype=np.float64).reshape(
                sensor_count, env.finger_sensor_field_sizes["force"]
            ),
            "proximity": np.asarray(
                self.obs["proximity_sensor"], dtype=np.float64
            ).reshape(sensor_count, env.finger_sensor_field_sizes["distance"]),
        }
        sensor_scales = {
            "tactile": self._sensor_scale(
                sensor_values["tactile"], self.FINGER_SENSOR_TACTILE_SCALE_DEFAULT
            ),
            "proximity": self._sensor_scale(
                sensor_values["proximity"], self.FINGER_SENSOR_DISTANCE_SCALE_DEFAULT
            ),
        }
        panel = np.full(
            (self.FINGER_SENSOR_PANEL_HEIGHT, self._panel_width(sensor_count), 3),
            self.FINGER_SENSOR_PANEL_BG,
            dtype=np.uint8,
        )

        for sensor_idx in range(sensor_count):
            x_base = self.FINGER_SENSOR_MARGIN + sensor_idx * (
                self.FINGER_SENSOR_BLOCK_WIDTH + self.FINGER_SENSOR_BLOCK_GAP
            )
            for kind in ("tactile", "proximity"):
                layout = self.FINGER_SENSOR_LAYOUTS[kind]
                self._draw_sensor_cluster(
                    panel,
                    kind,
                    x_base + layout["anchor"][0],
                    layout["anchor"][1],
                    sensor_values[kind][sensor_idx],
                    sensor_scales[kind],
                    layout["color"],
                    layout["slots"],
                )

        return panel
