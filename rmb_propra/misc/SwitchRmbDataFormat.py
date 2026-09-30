""""
Switch internal format of demonstration data
Switch RMB format file between RmbData-Compact (.rmb) and RmbData-SingleHDF5 (.hdf5). The format is automatically determined from the file extension.

Reference by https://github.com/isri-aist/RoboManipBaselines/tree/master/robo_manip_baselines/misc.
"""


import argparse
import os
from tqdm import tqdm

from robo_manip_baselines.common import RmbData


def find_rmb_directories(src_path):
    rmb_directories = []
    for root, directories, _ in os.walk(src_path):
        for directory in list(directories):
            if not directory.endswith(".rmb"):
                continue

            rmb_path = os.path.join(root, directory)
            if os.path.isfile(os.path.join(rmb_path, "main.rmb.hdf5")):
                rmb_directories.append(rmb_path)

            # An RMB directory is one dataset. Do not interpret nested paths as
            # additional datasets or reproduce .rmb directories in the output.
            directories.remove(directory)

    return sorted(rmb_directories)

def parse_argument():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("src_path", type=str, help="source directory path (*.hdf5 or *.rmb)")
    parser.add_argument("dst_path", type=str, help="destination directory path (*.hdf5 or *.rmb)")
    parser.add_argument("--force_overwrite", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_argument()

    # Check if the source path exists
    rmb_files = find_rmb_directories(args.src_path)
    if not rmb_files:
        raise FileNotFoundError(f"No .rmb files found in the source path: {args.src_path}")
    os.makedirs(args.dst_path, exist_ok=True)
    for rmb_file in tqdm(rmb_files, desc="Converting RMB files", unit="file"):
        dst_file = os.path.join(args.dst_path, os.path.relpath(rmb_file, args.src_path))
        dst_file = os.path.splitext(dst_file)[0] + (".hdf5" if dst_file.endswith(".rmb") else ".rmb")
        os.makedirs(os.path.dirname(dst_file), exist_ok=True)

        with RmbData(rmb_file) as rmb_data:
            rmb_data.dump_to_hdf5(dst_file, args.force_overwrite) if dst_file.endswith(".hdf5") else rmb_data.dump_to_rmb(dst_file, args.force_overwrite)
