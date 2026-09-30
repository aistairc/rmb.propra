"""
Generate per-trial videos with animated sensor graphs shown alongside the robot video.

For each trial, the original video and the sensor time-series (joint positions,
wrench, tactile, proximity, …) are composed into a single MP4 with a moving
time cursor so the robot motion and the sensor data are perfectly in sync.

Example:
    python VisualizeTactileProximityDataset.py ./data/pick_card_20260612_170648 \
        --keys measured_joint_pos measured_tactile_sensor measured_proximity_sensor
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARM_JOINT_NAMES = ["S-pan", "S-lift", "Elbow", "W1", "W2", "W3"]
GRIPPER_JOINT_NAME = "gripper"
ARM_COLORS = ["#d62728", "#ff7f0e", "#bc9a00", "#2ca02c", "#1f77b4", "#9467bd"]

# Light theme
_FIG_BG = "#ffffff"
_AX_BG = "#ffffff"
_TEXT_COLOR = "#333333"
_SPINE_COLOR = "#bbbbbb"
_GRID_COLOR = "#999999"

# --------------------------------------------------------------------------- #
# Subplot layout spec: key → [(title, dim_slice, colors, channel_labels)]     #
# dim_slice=None means "all dims"; degrees conversion applied for dim < 6     #
# --------------------------------------------------------------------------- #

_SUBPLOT_SPECS: dict[str, list[tuple]] = {
    "measured_joint_pos": [
        ("Arm pos [°]",    list(range(6)), ARM_COLORS,              ARM_JOINT_NAMES),
        ("Gripper [cnt]",  [6],            ["#1f77b4"],             [GRIPPER_JOINT_NAME]),
    ],
    "command_joint_pos": [
        ("Cmd arm [°]",    list(range(6)), ARM_COLORS,              ARM_JOINT_NAMES),
        ("Cmd grip [cnt]", [6],            ["#1f77b4"],             [GRIPPER_JOINT_NAME]),
    ],
    "measured_joint_vel": [
        ("Arm vel [°/s]",  list(range(6)), ARM_COLORS,              ARM_JOINT_NAMES),
    ],
    "measured_eef_wrench": [
        ("Force [N]",      [0, 1, 2],
         ["#d62728", "#2ca02c", "#1f77b4"], ["Fx", "Fy", "Fz"]),
        ("Torque [Nm]",    [3, 4, 5],
         ["#8b0000", "#006400", "#00008b"], ["Nx", "Ny", "Nz"]),
    ],
    "measured_tactile_sensor": [
        ("Tactile",
         None, ["#d62728", "#2ca02c", "#1f77b4"], ["x", "y", "z"]),
    ],
    "measured_proximity_sensor": [
        ("Proximity",
         None, None, [f"ch{i}" for i in range(6)]),
    ],
}

# Keys where dims 0-5 should be converted rad → deg
_DEGREE_KEYS = {"measured_joint_pos", "command_joint_pos", "measured_joint_vel"}


# --------------------------------------------------------------------------- #
# Helpers: trial loading / video discovery                                     #
# --------------------------------------------------------------------------- #

def load_trial(hdf5_path: Path) -> dict:
    """Load all plottable numeric time-series (plus 'time') from main.rmb.hdf5."""
    data: dict = {}
    with h5py.File(hdf5_path, "r") as h5:
        if "time" not in h5:
            raise KeyError(f"'time' dataset not found in {hdf5_path}")
        time = np.asarray(h5["time"][:], dtype=float)
        data["time"] = time
        for key, ds in h5.items():
            if key == "time" or not isinstance(ds, h5py.Dataset):
                continue
            if ds.dtype.kind not in "biuf" or ds.ndim not in (1, 2):
                continue
            if ds.shape[0] != len(time):
                continue
            data[key] = np.asarray(ds[:])
    return data


def find_videos(base_path: Path, pattern: str) -> list[Path]:
    """Return all videos matching `pattern` (filename or glob) under base_path."""
    if base_path.is_file():
        return [base_path]
    return sorted(base_path.rglob(pattern))


def _strip_rmb_suffixes(name: str) -> str:
    for suffix in (".rmb.mp4", ".rmb.hdf5", ".mp4", ".rmb"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def make_label(video_path: Path, base_path: Path) -> str:
    """Build a unique flat label from the video path relative to the base dir."""
    if base_path.is_file():
        # Single-file mode: label from the .rmb dir name + video name
        rel = Path(video_path.parent.name) / video_path.name
    else:
        try:
            rel = video_path.relative_to(base_path)
        except ValueError:
            rel = Path(video_path.name)
    parts = [_strip_rmb_suffixes(p) for p in rel.parts]
    return "__".join(parts)


# --------------------------------------------------------------------------- #
# Helper: probe video / encoder                                                #
# --------------------------------------------------------------------------- #

def _select_encoder() -> list[str]:
    """Pick the best available H.264-ish encoder with matching options."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True, text=True,
    ).stdout
    if " libx264 " in out:
        return ["-c:v", "libx264", "-preset", "fast", "-crf", "23"]
    if " libopenh264 " in out:
        return ["-c:v", "libopenh264", "-b:v", "4M"]
    return ["-c:v", "mpeg4", "-q:v", "5"]

def _video_info(video_path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-show_format", str(video_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    probe = json.loads(out.stdout)
    for s in probe.get("streams", []):
        if s.get("codec_type") != "video":
            continue
        rate = s.get("avg_frame_rate") or s.get("r_frame_rate", "0/1")
        fn, fd = map(int, rate.split("/"))
        if fn == 0 or fd == 0:
            fn, fd = map(int, s["r_frame_rate"].split("/"))
        fps = fn / fd
        dur = float(s.get("duration") or probe.get("format", {}).get("duration", 0.0))
        n_frames = int(s["nb_frames"]) if s.get("nb_frames") else int(round(dur * fps))
        return {
            "fps": fps,
            "duration": dur,
            "n_frames": n_frames,
            "width": s["width"],
            "height": s["height"],
        }
    raise ValueError(f"No video stream: {video_path}")


def _find_hdf5(video_path: Path) -> Path | None:
    """Return main.rmb.hdf5 in the same .rmb directory as the video."""
    for parent in video_path.parents:
        if parent.suffix == ".rmb":
            hdf5 = parent / "main.rmb.hdf5"
            return hdf5 if hdf5.exists() else None
    return None


# --------------------------------------------------------------------------- #
# Build subplot data list from requested keys                                  #
# --------------------------------------------------------------------------- #

def _build_subplot_data(data: dict, keys: list[str], degrees: bool) -> list[dict]:
    plots = []
    for key in keys:
        if key not in data:
            print(f"  Warning: '{key}' not in HDF5, skipping", file=sys.stderr)
            continue

        raw = data[key]
        if raw.ndim == 1:
            raw = raw[:, np.newaxis]
        n_dims = raw.shape[1]

        specs = _SUBPLOT_SPECS.get(key)
        if not specs:
            # Fallback: all dims in one subplot
            specs = [(key.replace("_", " "), None, None, None)]

        for title, dim_slice, colors, chan_labels in specs:
            if dim_slice is None:
                dim_slice = list(range(n_dims))
            avail = [d for d in dim_slice if d < n_dims]
            if not avail:
                continue

            do_deg = degrees and key in _DEGREE_KEYS
            sub_vals, sub_colors, sub_labels = [], [], []
            for i, d in enumerate(avail):
                v = raw[:, d].astype(float)
                if do_deg and d < 6:
                    v = np.degrees(v)
                sub_vals.append(v)
                if colors:
                    sub_colors.append(colors[i % len(colors)])
                else:
                    sub_colors.append(plt.get_cmap("tab10")(i % 10))
                if chan_labels and i < len(chan_labels):
                    sub_labels.append(chan_labels[i])
                else:
                    sub_labels.append(str(d))

            plots.append({"title": title, "values": sub_vals,
                          "colors": sub_colors, "labels": sub_labels})
    return plots


# --------------------------------------------------------------------------- #
# Matplotlib figure setup (pre-draw static part; cursor lines returned)       #
# --------------------------------------------------------------------------- #

def _setup_figure(
    t: np.ndarray,
    subplot_data: list[dict],
    width_px: int,
    height_px: int,
    dpi: int = 100,
) -> tuple:
    """
    Create figure with all data lines pre-drawn.
    Returns (fig, axes, cursor_lines).
    """
    n = len(subplot_data)
    fig, axes = plt.subplots(n, 1, figsize=(width_px / dpi, height_px / dpi),
                             dpi=dpi, squeeze=False)
    axes = axes.flatten()

    fig.patch.set_facecolor(_FIG_BG)
    t_end = float(t[-1])

    cursor_lines = []
    for ax, spec in zip(axes, subplot_data):
        ax.set_facecolor(_AX_BG)
        ax.tick_params(colors=_TEXT_COLOR, labelsize=6)
        for spine in ax.spines.values():
            spine.set_color(_SPINE_COLOR)

        for v, c, lbl in zip(spec["values"], spec["colors"], spec["labels"]):
            ax.plot(t, v, color=c, linewidth=1.0, label=lbl, alpha=0.9)

        vline = ax.axvline(x=0.0, color="#ff3333", linewidth=1.8, zorder=20)
        cursor_lines.append(vline)

        ax.set_xlim(0, t_end)
        ax.set_ylabel(spec["title"], color=_TEXT_COLOR, fontsize=6.5,
                      rotation=0, labelpad=50, va="center")
        ax.grid(True, alpha=0.3, color=_GRID_COLOR, linewidth=0.5)
        ax.legend(fontsize=5.5, loc="upper right",
                  facecolor=_FIG_BG, edgecolor=_SPINE_COLOR,
                  labelcolor=_TEXT_COLOR, framealpha=0.85,
                  ncol=min(len(spec["values"]), 4),
                  handlelength=1.0, borderpad=0.3)

    axes[-1].set_xlabel("Time [s]", color=_TEXT_COLOR, fontsize=7)
    plt.tight_layout(pad=0.4)

    return fig, axes, cursor_lines


# --------------------------------------------------------------------------- #
# Per-trial video generator                                                    #
# --------------------------------------------------------------------------- #

def generate_one(
    video_path: Path,
    hdf5_path: Path,
    output: Path,
    layout: str,
    sensor_keys: list[str],
    video_width: int,
    video_height: int,
    graph_dim: int,
    degrees: bool,
    dpi: int = 100,
) -> bool:
    """
    Render one sensor-overlay video.  Returns True on success.

    layout='right'  → video | graph  (graph_dim = graph width,  height shared)
    layout='bottom' → video / graph  (graph_dim = graph height, width shared)
    """
    data = load_trial(hdf5_path)
    t = data["time"] - data["time"][0]
    t_dur = float(t[-1])

    info = _video_info(video_path)
    fps = info["fps"]
    n_frames = info["n_frames"]
    v_dur = info["duration"]

    # --- Figure size ---
    if layout == "right":
        graph_w, graph_h = graph_dim, video_height
    else:
        graph_w, graph_h = video_width, graph_dim

    subplot_data = _build_subplot_data(data, sensor_keys, degrees)
    if not subplot_data:
        print("  Error: no valid sensor keys", file=sys.stderr)
        return False

    fig, axes, cursor_lines = _setup_figure(t, subplot_data, graph_w, graph_h, dpi=dpi)

    # Pre-draw once; cache per-axis backgrounds WITHOUT the cursor for fast blitting
    fig.canvas.draw()
    actual_w, actual_h = fig.canvas.get_width_height()

    for vline in cursor_lines:
        vline.set_visible(False)
    fig.canvas.draw()
    bg_cache = [fig.canvas.copy_from_bbox(ax.bbox) for ax in axes]
    for vline in cursor_lines:
        vline.set_visible(True)

    output.parent.mkdir(parents=True, exist_ok=True)

    # --- FFmpeg filter: scale video tile, then hstack/vstack with graph pipe ---
    vf = (
        f"fps={fps},setpts=PTS-STARTPTS,"
        f"scale={video_width}:{video_height}:force_original_aspect_ratio=decrease,"
        f"pad={video_width}:{video_height}:(ow-iw)/2:(oh-ih)/2:black,"
        f"setsar=1,format=rgb24"
    )
    if layout == "right":
        # graph pipe → exact same height as video tile
        filt = (
            f"[0:v]{vf}[v0];"
            f"[1:v]scale=-2:{video_height},format=rgb24[g0];"
            f"[v0][g0]hstack=shortest=1[out]"
        )
    else:
        filt = (
            f"[0:v]{vf}[v0];"
            f"[1:v]scale={video_width}:-2,format=rgb24[g0];"
            f"[v0][g0]vstack=shortest=1[out]"
        )

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgba",
        "-s", f"{actual_w}x{actual_h}",
        "-r", str(fps),
        "-i", "pipe:0",
        "-filter_complex", filt,
        "-map", "[out]", "-an",
        *_select_encoder(),
        "-pix_fmt", "yuv420p",
        str(output),
    ]

    print(
        f"  {n_frames} frames | video {video_width}×{video_height} | "
        f"graph {actual_w}×{actual_h} | layout={layout}",
        file=sys.stderr,
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    try:
        for i in range(n_frames):
            # Map video frame time → HDF5 time coordinate
            t_cursor = (i / fps) * (t_dur / v_dur) if v_dur > 0 else (i / fps)
            t_cursor = float(np.clip(t_cursor, 0.0, t_dur))

            # Blit: restore static background, update cursor, blit region
            for ax, vline, bg in zip(axes, cursor_lines, bg_cache):
                fig.canvas.restore_region(bg)
                vline.set_xdata([t_cursor, t_cursor])
                ax.draw_artist(vline)
                fig.canvas.blit(ax.bbox)

            proc.stdin.write(fig.canvas.buffer_rgba())

    except BrokenPipeError:
        print("  Warning: ffmpeg pipe closed early", file=sys.stderr)
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        retcode = proc.wait()

    plt.close(fig)

    if retcode != 0:
        print(f"  ✗ Failed: {output}", file=sys.stderr)
        return False
    print(f"  ✓ {output}", file=sys.stderr)
    return True


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate per-trial videos with animated sensor graphs shown alongside "
            "the robot video."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("path", type=Path, help="Base directory to search")
    parser.add_argument(
        "--video-name", "-n",
        default="front_rgb_image.rmb.mp4",
        help="Video filename or glob pattern (e.g. '*_rgb_image.rmb.mp4')",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("sensor_videos"),
        help="Output directory for generated videos",
    )
    parser.add_argument(
        "--layout",
        choices=["right", "bottom"],
        default="right",
        help="'right': graph to the right of video; 'bottom': graph below video",
    )
    parser.add_argument(
        "--keys", "-k",
        nargs="+",
        default=[
            "measured_joint_pos",
            "measured_eef_wrench",
            "measured_tactile_sensor",
            "measured_proximity_sensor",
        ],
        metavar="KEY",
        help=(
            "Sensor keys to plot (any numeric HDF5 key works).  Known layouts: "
            + ", ".join(_SUBPLOT_SPECS.keys())
        ),
    )
    parser.add_argument("--video-width",  type=int, default=640, help="Video tile width [px]")
    parser.add_argument("--video-height", type=int, default=480, help="Video tile height [px]")
    parser.add_argument(
        "--graph-dim", type=int, default=480,
        help="Graph width (layout=right) or height (layout=bottom) [px]",
    )
    parser.add_argument(
        "--no-degrees", action="store_true",
        help="Show arm joints in radians instead of degrees",
    )

    args = parser.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"Error: '{tool}' not found in PATH", file=sys.stderr)
            sys.exit(1)

    base_path = args.path.resolve()
    if not base_path.exists():
        print(f"Error: {base_path} does not exist", file=sys.stderr)
        sys.exit(1)

    print(f"Searching for '{args.video_name}' under {base_path}...")
    videos = find_videos(base_path, args.video_name)

    if not videos:
        print("No videos found.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(videos)} videos")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    for video_path in videos:
        hdf5_path = _find_hdf5(video_path)
        label = make_label(video_path, base_path)

        if hdf5_path is None:
            print(f"[{label}] Warning: no main.rmb.hdf5 found, skipping", file=sys.stderr)
            continue

        output = args.output_dir / f"{label}_sensor.mp4"
        print(f"\n[{label}]")

        ok = generate_one(
            video_path=video_path,
            hdf5_path=hdf5_path,
            output=output,
            layout=args.layout,
            sensor_keys=args.keys,
            video_width=args.video_width,
            video_height=args.video_height,
            graph_dim=args.graph_dim,
            degrees=not args.no_degrees,
        )
        if ok:
            n_ok += 1

    print(f"\nDone. {n_ok}/{len(videos)} trials → {args.output_dir}/")


if __name__ == "__main__":
    main()
