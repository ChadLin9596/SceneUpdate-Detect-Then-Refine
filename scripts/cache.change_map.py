import argparse
import json
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

# https://github.com/ChadLin9596/python_utils
import py_utils.utils
import py_utils.voxel_grid

# https://github.com/ChadLin9596/SceneEdited-Dataset
import scene_edited_dataset as dataset

# this repo
import scene_update.pcd_change_detection as models


def make_key(scene_id, version):
    return ".".join([scene_id, version])


def get_img_vox(scene, index, method):

    if method == "vggt":
        xyz = scene.get_VGGT_xyz(index)
    elif method == "mapany":
        xyz = scene.get_mapany_xyz(index)
    elif method == "depany":
        xyz = scene.get_DA_xyz(index)
    elif method == "colmap":
        xyz = scene.get_COLMAP_xyz(index)

    valid = np.all(np.isfinite(xyz), axis=-1)  # (H, W)
    vg = py_utils.voxel_grid.VoxelGrid(xyz[valid], voxel_size=scene.voxel_size)
    return vg, valid


def get_center(vox):
    center = np.min(vox, axis=0) + np.max(vox, axis=0)
    center = center // 2
    return center


def main(scene_id, version, method, checkpoint, output, overwrite):

    file = os.path.join(output, make_key(scene_id, version) + ".pkl")
    if os.path.exists(file) and not overwrite:
        return

    if os.path.exists(file) and overwrite:
        print(f"Overwrite existing {file}")

    checkpoint = torch.load(checkpoint)

    epoch = checkpoint["epoch"]
    print(f"Loaded checkpoint from epoch {epoch}")

    args = checkpoint["args"]
    print(json.dumps(args, indent=4))

    #### load model ####
    model = models.get_model("ME_CPT")
    model.load_state_dict(checkpoint["model"])
    model = model.to("cuda").eval()

    #### load scene ####
    scene = dataset.SingleScene(scene_id, version)
    voxel_size = scene.voxel_size

    N = len(scene)

    #### inference ####
    prog = py_utils.utils.ProgressTimer()
    prog.tic(N)

    results = {"prob_lid": [], "prob_img": []}

    for index in range(N):

        # lidar
        vox_unc = scene.get_unchanged_vox_nearest_center(index) // voxel_size
        vox_add = scene.get_added_vox_nearest_center(index) // voxel_size
        vox_lid = np.vstack([vox_unc, vox_add])

        # Image
        vg, valid_map = get_img_vox(scene, index, method)
        vox_img = vg.voxel_indices

        # xyz feat
        _center = get_center(vox_unc)
        vox_lid_feat = vox_lid - _center
        vox_img_feat = vox_img - _center

        N1 = len(vox_lid)
        N2 = len(vox_img)

        # input concatenation
        vox = np.vstack([vox_lid, vox_img])
        min_vox = np.min(vox, axis=0)
        vox_feat = np.vstack([vox_lid_feat, vox_img_feat])
        src_flag = np.hstack([np.zeros(N1), np.ones(N2)])
        vox_feat = np.vstack([vox_feat.T, src_flag]).T

        # form into ME-CPT format
        coords = (vox - min_vox) * voxel_size + voxel_size / 2
        feats = vox_feat
        grid_coords = vox - min_vox
        offsets = [N1 + N2]

        with torch.no_grad():
            coords = torch.from_numpy(coords).float()
            feats = torch.from_numpy(feats).float()
            grid_coords = torch.from_numpy(grid_coords).int()
            offsets = torch.tensor(offsets, dtype=torch.long)
            offsets = torch.cumsum(offsets, dim=0)

            input_dict = {
                "coord": coords,
                "feat": feats,
                "grid_coord": grid_coords,
                "offset": offsets,
            }

            # (N1 + N2, 4)
            outputs = model.forward_inference_label(input_dict)
            prob_lid = F.softmax(outputs[:N1, :2], dim=-1).cpu().numpy()
            prob_vox_img = F.softmax(outputs[N1:, 2:], dim=-1).cpu().numpy()

        # repeat a voxel label based on the number of points in that voxel
        prob_vox_img = np.repeat(prob_vox_img, vg.voxel_counts, axis=0)

        # recover the voxel labels back to the original order
        prob_vox_img = prob_vox_img[vg.sorted_to_original_point_indices]

        H, W = scene.get_figsize(index)
        prob_img = np.full((H, W, 2), np.nan, dtype=np.float64)
        prob_img[valid_map] = prob_vox_img

        results["prob_lid"].append(prob_lid)
        results["prob_img"].append(prob_img)

        prog.toc()

    with open(file, "wb") as fd:
        pickle.dump(results, fd)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("scene_id", type=str)
    parser.add_argument("version", type=str)
    parser.add_argument("method", type=str)
    parser.add_argument("checkpoint", type=str)

    parser.add_argument("--output", type=str, default=".cache")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    main(
        args.scene_id,
        args.version,
        args.method,
        args.checkpoint,
        args.output,
        args.overwrite,
    )
