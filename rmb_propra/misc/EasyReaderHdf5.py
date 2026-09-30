import argparse
import os
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg


DEFAULT_PLOT_KEYS = [
    "measured_eef_pose_rel",
    "command_eef_pose_rel",
    "measured_eef_wrench",
    "measured_gripper_joint_pos",
    "measured_force_sensor",
    "measured_sound_sensor",
    "measured_proximity_sensor",
    "measured_tactile_sensor",
    "measured_torque_sensor",
]


def cli():
    parser = argparse.ArgumentParser(
        description="Read RMB HDF5 and optionally replay synced videos."
    )
    parser.add_argument("h5_path", type=str, help="Path to the HDF5 file")
    parser.add_argument(
        "--save-plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save plottable numeric datasets as PNG files",
    )
    parser.add_argument(
        "--play",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Replay sibling .mp4 videos synced with the HDF5 time axis",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for realtime replay",
    )
    parser.add_argument(
        "--max-plots",
        type=int,
        default=6,
        help="Maximum number of plot panels in the live viewer when --plot-keys is not set",
    )
    parser.add_argument(
        "--plot-keys",
        nargs="*",
        default=None,
        help="Exact dataset keys to show in the live viewer",
    )
    parser.add_argument(
        "--window-name",
        type=str,
        default="RMB Synced Viewer",
        help="OpenCV window title for realtime replay",
    )
    return parser.parse_args()


def prepare_plot_array(key, data):
    plot_data = np.asarray(data)
    if "_joint_pos" in key or "_eef_" in key:
        plot_data = plot_data[:, :6]
    if plot_data.ndim == 2 and plot_data.shape[1] == 1:
        plot_data = plot_data[:, 0]
    return plot_data


def is_plottable_dataset(key, dataset):
    if not isinstance(dataset, h5py.Dataset):
        return False
    if dataset.dtype.kind not in "biuf":
        return False
    if dataset.ndim not in (1, 2):
        return False
    if key == "time":
        return False
    return True


def load_hdf5(h5_path):
    metadata = {}
    plottable = {}

    with h5py.File(h5_path, "r") as h5:
        for key in h5.keys():
            dataset = h5[key]
            metadata[key] = {
                "shape": dataset.shape,
                "dtype": str(dataset.dtype),
                "chunks": dataset.chunks,
            }
            print(
                f"{key}: shape {dataset.shape}, dtype {dataset.dtype}, chunks={dataset.chunks}"
            )

        time_data = np.asarray(h5["time"][:]) if "time" in h5 else None
        for key in h5.keys():
            dataset = h5[key]
            if not is_plottable_dataset(key, dataset):
                continue
            data = prepare_plot_array(key, dataset[:])
            if time_data is not None and data.shape[0] != len(time_data):
                print(
                    f"{key}: leading length {data.shape[0]} does not match time length {len(time_data)}, skipping."
                )
                continue
            plottable[key] = data

    return metadata, time_data, plottable


def save_plots(h5_path, time_data, plottable):
    save_dir = Path("./data/hdf5_plots")
    save_dir.mkdir(parents=True, exist_ok=True)

    for key, data in plottable.items():
        plt.figure(figsize=(10, 6))
        if data.ndim == 1:
            x = time_data if time_data is not None else np.arange(len(data))
            plt.plot(x, data)
            plt.ylabel(key)
        else:
            x = time_data if time_data is not None else np.arange(data.shape[0])
            for i in range(data.shape[1]):
                plt.plot(x, data[:, i], label=f"{key}_{i}")
            plt.ylabel(key)
            plt.legend()
        plt.title(key)
        plt.xlabel("Time [s]" if time_data is not None else "Timestep")
        plt.tight_layout()
        save_path = save_dir / f"{key}.png"
        plt.savefig(save_path)
        plt.close()
        print(f"Saved: {save_path}")


def find_video_paths(h5_path):
    h5_file = Path(h5_path)
    video_paths = sorted(h5_file.parent.glob("*.mp4"))
    return [path for path in video_paths if path.is_file()]


def select_live_plot_keys(plottable, requested_keys, max_plots):
    if requested_keys is not None:
        missing_keys = [key for key in requested_keys if key not in plottable]
        if missing_keys:
            print(f"Missing plot keys: {missing_keys}")
        return [key for key in requested_keys if key in plottable]

    selected = [key for key in DEFAULT_PLOT_KEYS if key in plottable]
    if len(selected) >= max_plots:
        return selected[:max_plots]

    for key in plottable:
        if key in selected:
            continue
        selected.append(key)
        if len(selected) >= max_plots:
            break
    return selected


def has_gui_display():
    return (
        os.name == "nt"
        or bool(os.environ.get("DISPLAY"))
        or bool(os.environ.get("WAYLAND_DISPLAY"))
        or bool(os.environ.get("MIR_SOCKET"))
    )


def build_plot_panel(time_data, plottable, plot_keys):
    if not plot_keys:
        return None

    fig, axes = plt.subplots(len(plot_keys), 1, figsize=(12, 2.4 * len(plot_keys)))
    if len(plot_keys) == 1:
        axes = [axes]

    cursor_lines = []
    for ax, key in zip(axes, plot_keys):
        data = plottable[key]
        if data.ndim == 1:
            ax.plot(time_data, data, linewidth=1.0)
        else:
            for i in range(data.shape[1]):
                ax.plot(time_data, data[:, i], linewidth=1.0, label=f"{key}_{i}")
            ax.legend(loc="upper right", fontsize=7, ncol=min(3, data.shape[1]))
        ax.set_title(key, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(time_data[0], time_data[-1])
        cursor = ax.axvline(time_data[0], color="red", linestyle="--", linewidth=1.0)
        cursor_lines.append(cursor)

    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    return fig, canvas, cursor_lines


def render_plot_panel(plot_panel, current_time):
    if plot_panel is None:
        return None

    fig, canvas, cursor_lines = plot_panel
    for cursor in cursor_lines:
        cursor.set_xdata([current_time, current_time])
    canvas.draw()
    image = np.asarray(canvas.buffer_rgba())[:, :, :3]
    return image


def resize_keep_aspect(image, target_width):
    if image.shape[1] == target_width:
        return image
    scale = target_width / image.shape[1]
    target_height = max(1, int(round(image.shape[0] * scale)))
    import cv2

    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)


def make_tile_row(images):
    if not images:
        return None

    import cv2

    max_height = max(image.shape[0] for image in images)
    padded = []
    for image in images:
        if image.shape[0] != max_height:
            image = cv2.copyMakeBorder(
                image,
                0,
                max_height - image.shape[0],
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(0, 0, 0),
            )
        padded.append(image)
    return np.concatenate(padded, axis=1)


def add_label(image, text):
    import cv2

    labeled = image.copy()
    cv2.rectangle(labeled, (0, 0), (labeled.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(
        labeled,
        text,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return labeled


def pad_to_width(image, target_width):
    import cv2

    if image.shape[1] >= target_width:
        return image
    return cv2.copyMakeBorder(
        image,
        0,
        0,
        0,
        target_width - image.shape[1],
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )


def append_status_bar(image, text):
    import cv2

    bar_height = 30
    status = np.zeros((bar_height, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        status,
        text,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([image, status], axis=0)


def build_frame(idx, time_data, caps, plot_panel):
    import cv2

    tiles = []
    for label, cap in caps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        tiles.append(add_label(frame, label))

    if not tiles:
        return None

    grid_width = 2 if len(tiles) > 1 else 1
    rows = []
    for row_idx in range(0, len(tiles), grid_width):
        rows.append(make_tile_row(tiles[row_idx : row_idx + grid_width]))
    max_row_width = max(row.shape[1] for row in rows)
    rows = [pad_to_width(row, max_row_width) for row in rows]
    video_panel = np.concatenate(rows, axis=0) if len(rows) > 1 else rows[0]

    plot_image = render_plot_panel(plot_panel, time_data[idx])
    if plot_image is not None:
        plot_image = resize_keep_aspect(plot_image, video_panel.shape[1])
        plot_image = cv2.cvtColor(plot_image, cv2.COLOR_RGB2BGR)
        frame = np.concatenate([video_panel, plot_image], axis=0)
    else:
        frame = video_panel

    status_text = (
        f"step={idx + 1}/{len(time_data)}  time={time_data[idx]:.3f}s  "
        "space=pause/resume  a/d=step  q=quit"
    )
    frame = append_status_bar(frame, status_text)
    return frame


def play_synced_viewer(h5_path, time_data, plottable, args):
    if time_data is None:
        print("No time dataset found, skipping realtime replay.")
        return
    if len(time_data) == 0:
        print("Empty time dataset, skipping realtime replay.")
        return
    if args.speed <= 0:
        raise ValueError("--speed must be > 0")

    video_paths = find_video_paths(h5_path)
    if not video_paths:
        print(f"No sibling mp4 files found next to {h5_path}, skipping replay.")
        return
    if not has_gui_display():
        print("No GUI display detected, skipping realtime replay.")
        return

    import cv2

    caps = []
    try:
        for video_path in video_paths:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"Failed to open video: {video_path}")
                cap.release()
                continue
            caps.append((video_path.stem, cap))

        if not caps:
            print("No readable videos found, skipping replay.")
            return

        frame_count = min(
            len(time_data),
            *[
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for _, cap in caps
                if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
            ],
        )
        if frame_count <= 0:
            print("No video frames found, skipping replay.")
            return

        time_data = time_data[:frame_count]
        plot_keys = select_live_plot_keys(plottable, args.plot_keys, args.max_plots)
        plot_panel = build_plot_panel(time_data, plottable, plot_keys)

        print(
            f"Open synced viewer with {len(caps)} video(s), {frame_count} frame(s), speed={args.speed}x"
        )

        paused = False
        idx = 0
        while True:
            frame = build_frame(idx, time_data, caps, plot_panel)
            if frame is None:
                break
            cv2.imshow(args.window_name, frame)

            if paused:
                key = cv2.waitKey(30) & 0xFF
            else:
                if idx + 1 < frame_count:
                    dt = max(0.0, time_data[idx + 1] - time_data[idx]) / args.speed
                else:
                    dt = 1.0 / max(args.speed, 1e-6)
                wait_ms = max(1, int(round(dt * 1000.0)))
                key = cv2.waitKey(wait_ms) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
                continue
            if key in (ord("d"), 83):
                idx = min(idx + 1, frame_count - 1)
                paused = True
                continue
            if key in (ord("a"), 81):
                idx = max(idx - 1, 0)
                paused = True
                continue
            if paused:
                continue

            idx += 1
            if idx >= frame_count:
                break

    finally:
        for _, cap in caps:
            cap.release()
        try:
            import cv2

            cv2.destroyAllWindows()
        except Exception:
            pass
        if "plot_panel" in locals() and plot_panel is not None:
            plt.close(plot_panel[0])


def main():
    args = cli()
    metadata, time_data, plottable = load_hdf5(args.h5_path)
    if args.save_plots:
        save_plots(args.h5_path, time_data, plottable)
    if args.play:
        play_synced_viewer(args.h5_path, time_data, plottable, args)


if __name__ == "__main__":
    main()
