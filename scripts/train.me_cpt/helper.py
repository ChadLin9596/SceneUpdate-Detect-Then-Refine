import os

_pre_cwd = os.path.realpath(os.getcwd())

import argparse
import yaml
import numpy as np
import torch.optim as optim

# https://github.com/ChadLin9596/python_utils
import py_utils.utils
import py_utils.utils_torch

# https://github.com/ChadLin9596/SceneEdited-Dataset
import scene_edited_dataset.wrappers as wrappers

_dry = False
_device = "cuda"
_verbose = False
_prefix = " " * 4
_seed = 123


def setup_env(**env):
    global _dry, _device, _verbose, _seed

    _dry = env.get("dry", False)
    _device = env.get("device", "cuda")
    _verbose = env.get("verbose", False)
    _seed = env.get("seed", 123)

    if _dry or not py_utils.utils.is_connect_to_network():
        os.environ["WANDB_MODE"] = "offline"


def xprint(*args):
    if _verbose:
        print(_prefix, *args)


def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="YAML configuration file")
    args = parser.parse_args()

    config = args.config
    if config != os.path.abspath(config):
        config = os.path.join(_pre_cwd, config)

    with open(config, "r") as fd:
        args = yaml.safe_load(fd)

    return args


def get_output_path_by_utc(output_path=None, prefix="", suffix=""):

    if output_path is None or len(output_path) == 0:
        output_path = os.getcwd()

    output_path = os.path.abspath(output_path)
    os.makedirs(output_path, exist_ok=True)
    assert os.path.exists(output_path)

    # specify directory by using utc time
    # YYYY-MM-DD.hh-mm-ss
    utctime = py_utils.utils.get_utc_time()
    name = prefix + utctime + suffix

    output_path = os.path.join(output_path, name)

    # try to avoid race-condition(save checkpoint in the same output_path)
    cnt = 0
    while os.path.exists(output_path):

        if cnt == 0:
            output_path += "." + str(cnt)
            cnt += 1
            continue

        output_path = output_path.split(".")[:-1]
        output_path = ".".join(output_path)
        output_path += "." + str(cnt)
        cnt += 1

    return output_path


def get_optimizer(optim_args, model):

    choice = optim_args["choice"]

    if choice == "SGD":
        return optim.SGD(
            model.parameters(),
            lr=float(optim_args["lr-rate"]),
            momentum=float(optim_args.get("momentum", 0.9)),
            weight_decay=float(optim_args.get("weight-decay", 1e-4)),
        )

    if choice == "Adam":
        return optim.Adam(
            model.parameters(),
            lr=float(optim_args["lr-rate"]),
            betas=tuple(optim_args.get("betas", [0.9, 0.999])),
            weight_decay=float(optim_args.get("weight-decay", 0.0)),
        )

    if choice == "AdamW":
        return optim.AdamW(
            model.parameters(),
            lr=float(optim_args["lr-rate"]),
            betas=tuple(optim_args.get("betas", [0.9, 0.999])),
            weight_decay=float(optim_args.get("weight-decay", 1e-2)),
        )

    raise NotImplementedError(f"Optimizer '{choice}' is not supported.")


def get_scheduler(scheduler_args, optimizer):

    choice = scheduler_args["choice"]
    initial_lr = scheduler_args["initial-lr"]
    final_lr = scheduler_args["final-lr"]
    total_epoch = scheduler_args["total-epochs"]
    warmup_epoch = scheduler_args.get("warmup-epochs", -1)

    if choice not in ("cosine", "exp", "linear"):
        raise NotImplementedError(f"Scheduler '{choice}' is not supported.")

    scheduler = py_utils.utils_torch.CustomizedLRScheduler(
        optimizer,
        mode=choice,
        total_epoch=total_epoch,
        final_scale=final_lr / initial_lr,
        warmup_epoch=warmup_epoch,
    )

    return scheduler


def setup_output_directory(**kwargs):
    """
    checkpoint directory:

    ├──prefix + output-path (utc time) + suffix
    │   │
    │   ├── args.json    <- config. yaml file for this particular training
    │   │
    │   ├── checkpoints  <- pytorch model training weight
    │   │   └── ...
    │   │
    │   ├── logs         <- evaluation json files
    │   │   └── ...
    │   │
    │   └── wandb        <- initialized by wandb
    │       └── ...
    """

    output_path = get_output_path_by_utc(
        output_path=kwargs.get("output-path", ""),
        prefix=kwargs.get("prefix", ""),
        suffix=kwargs.get("suffix", ""),
    )

    os.makedirs(output_path, exist_ok=True)
    os.makedirs(os.path.join(output_path, "logs"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "checkpoints"), exist_ok=True)

    return output_path


class DataWrapper(wrappers.Base, wrappers.augment.RandShiftAndRotateMixin):
    """Modified from scene_edited_dataset.LidarImageCDWrapper"""

    def __init__(
        self,
        scene,
        method="vggt",
        feat_choice="rgb",
        cd_label_strategy="soft",
        # RandShiftAndRotateMixin
        shift_range=[0, 0, 0],
        rotation_ks=[0],
    ):
        super().__init__()

        self.scene = scene
        feat_choice = None if feat_choice == "NULL" else feat_choice
        self.feat_choice = feat_choice
        self.cd_label_strategy = cd_label_strategy
        self.method = method

        # RandShiftAndRotateMixin
        self.shift_range = shift_range
        self.rotation_ks = rotation_ks

    def __len__(self):
        return len(self.scene)

    def __getitem__(self, index):

        scene = self.scene
        voxel_size = self.scene.voxel_size

        # voxel indices
        vox_unc = scene.get_unchanged_vox_nearest_center(index) // voxel_size
        vox_add = scene.get_added_vox_nearest_center(index) // voxel_size
        vox_del = scene.get_deleted_vox_nearest_center(index) // voxel_size

        # voxel colors
        vox_unc_rgb = scene.get_unchanged_vox_nearest_center_rgb(index)
        vox_add_rgb = scene.get_added_vox_nearest_center_rgb(index)

        # Image
        if self.method == "vggt":
            vox_img, vox_img_rgb = scene.get_VGGT_vox_rgb(index)
        elif self.method == "mapany":
            vox_img, vox_img_rgb = scene.get_mapany_vox_rgb(index)
        elif self.method == "depany":
            vox_img, vox_img_rgb = scene.get_DA_vox_rgb(index)
        elif self.method == "colmap":
            vox_img, vox_img_rgb = scene.get_colmap_vox_rgb(index)
        else:
            raise ValueError

        vox_img = vox_img // voxel_size

        # ========================== #
        # Random Rotation & Deletion #
        # ========================== #

        _rot_k = self.get_rotation_k()
        _shift = self.get_shift()
        _center = self.get_center(vox_unc)

        vox_unc = self.apply_rotation(vox_unc, _rot_k, _center) + _shift
        vox_add = self.apply_rotation(vox_add, _rot_k, _center) + _shift
        vox_del = self.apply_rotation(vox_del, _rot_k, _center) + _shift
        vox_img = self.apply_rotation(vox_img, _rot_k, _center) + _shift

        # ======== #
        # Features #
        # ======== #

        _center = self.get_center(vox_unc)
        vox_unc_feat = self._formulate_feature(vox_unc, vox_unc_rgb, _center)
        vox_add_feat = self._formulate_feature(vox_add, vox_add_rgb, _center)
        vox_img_feat = self._formulate_feature(vox_img, vox_img_rgb, _center)

        # ========= #
        # CD Labels #
        # ========= #

        vox_1 = np.vstack([vox_unc, vox_add])  # unchanged + outdated(add)
        vox_feat_1 = np.vstack([vox_unc_feat, vox_add_feat])
        vox_cd_1 = np.hstack([np.zeros(len(vox_unc)), np.ones(len(vox_add))])

        func = wrappers.loss.hard_targets
        if self.cd_label_strategy == "soft":
            func = wrappers.loss.soft_targets

        vox_2 = vox_img
        vox_feat_2 = vox_img_feat
        vox_cd_2 = func(vox_2, vox_del)

        vox_cd_labels_1 = np.vstack([1 - vox_cd_1, vox_cd_1]).T
        vox_cd_labels_2 = np.vstack([1 - vox_cd_2, vox_cd_2]).T

        R = {
            "idx": index,
            "vox_1": vox_1,
            "vox_2": vox_2,
            "vox_feat_1": vox_feat_1,
            "vox_feat_2": vox_feat_2,
            "vox_cd_gt_1": vox_cd_labels_1,
            "vox_cd_gt_2": vox_cd_labels_2,
        }
        return R
