import argparse
import importlib
import sys
from pathlib import Path

from rmb_propra.common.RmbCompat import apply_rmb_multisensor_patches
from rmb_propra.policy import PRETRAIN_MODULES

import rmb_propra  # noqa: F401

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# TODO: Temporary setting to fix an error of initializing cuDNN backends in some environments.
import torch
torch.backends.cudnn.enabled = False

# Artifact saved by every Pretrain<method> class at the very end of run().
# Its presence means the pretraining of that checkpoint_dir already ran to completion.
FINAL_PRETRAIN_CKPT_NAME = "pretrain_last.ckpt"


def find_completed_pretrain_ckpt(argv):
    """Return the final pretrain checkpoint in the requested checkpoint_dir, if any."""
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@", add_help=False)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    args, _ = parser.parse_known_args(argv)

    if args.checkpoint_dir is None:
        # The policy class falls back to a timestamped directory, which is always new.
        return None

    ckpt_path = Path(args.checkpoint_dir) / FINAL_PRETRAIN_CKPT_NAME
    return ckpt_path if ckpt_path.is_file() else None


class PretrainMainRmbMultiSensor:
    pretrain_modules = PRETRAIN_MODULES
    method_choices = list(pretrain_modules.keys())

    def __init__(self):
        self.setup_args()

    def setup_args(self):
        parser = argparse.ArgumentParser(
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
            description="Meta parser for the Stage-1 pretraining entrypoints.",
            fromfile_prefix_chars="@",
            add_help=False,
        )
        parser.add_argument(
            "method",
            type=str,
            nargs="?",
            default=None,
            choices=self.method_choices,
            help="pretraining method",
        )
        parser.add_argument(
            "-h",
            "--help",
            action="store_true",
            help="Show this help message and continue",
        )
        parser.add_argument(
            "--force_pretrain",
            action="store_true",
            help="run pretraining even if a final checkpoint already exists in checkpoint_dir",
        )
        self.args, remaining_argv = parser.parse_known_args()
        sys.argv = [sys.argv[0]] + remaining_argv
        if self.args.method is None:
            parser.print_help()
            sys.exit(1)
        if self.args.help:
            parser.print_help()
            print("\n================================\n")
            sys.argv += ["--help"]

    def run(self):
        if not self.args.help and not self.args.force_pretrain:
            ckpt_path = find_completed_pretrain_ckpt(sys.argv[1:])
            if ckpt_path is not None:
                print(
                    f"[{self.__class__.__name__}] Skip pretraining because a completed "
                    f"checkpoint already exists: {ckpt_path}\n"
                    f"[{self.__class__.__name__}] Pass --force_pretrain to run it anyway."
                )
                return

        pretrain_module = importlib.import_module(self.pretrain_modules[self.args.method])
        pretrain_class = getattr(pretrain_module, f"Pretrain{self.args.method}")
        pretrain = pretrain_class()
        pretrain.run()
        pretrain.close()


def main():
    apply_rmb_multisensor_patches()
    main_obj = PretrainMainRmbMultiSensor()
    main_obj.run()


if __name__ == "__main__":
    main()
