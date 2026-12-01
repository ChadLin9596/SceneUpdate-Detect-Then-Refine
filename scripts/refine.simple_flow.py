import os
import argparse
import numpy as np
import pickle

# https://github.com/ChadLin9596/python_utils
import py_utils.utils as utils
import py_utils.utils_torch as utils_torch

# https://github.com/ChadLin9596/SceneEdited-Dataset
import scene_edited_dataset as dataset

# this repo
import scene_update.pcd_refinement as pcd_refinement
import scene_update.pcd_refinement.flow_match as flow_match
import scene_update.pcd_refinement.evaluation as evaluation


def get_change_maps(scene_id, version, cd_cached_dir):

    scene = dataset.SingleScene(scene_id, version)

    N = len(scene)
    H, W = scene.get_figsize(0)
    change_maps = np.zeros((N, H, W), dtype=bool)

    if cd_cached_dir != "NULL":
        file = f"{scene_id}.{version}.pkl"
        file = os.path.join(cd_cached_dir, file)
        with open(file, "rb") as fd:
            change_maps = pickle.load(fd)
            change_maps = np.stack(change_maps["prob_img"])
            change_maps = change_maps[..., 1] > 0.5

    return change_maps


def refine_one_scene(args, scene_id, version):

    method = args.method
    cd_cached_dir = args.cd_cached_dir
    replace_w_colmap = args.replace_w_colmap
    laplacian_regularize = args.laplacian_regularize
    percentile_thre = 90
    scale = 50.0

    scene = dataset.SingleScene(scene_id, version)
    change_maps = get_change_maps(scene_id, version, cd_cached_dir)
    chunk_indices = dataset._prepare_chunk_indices(range(len(scene)))

    ################################################################
    train_models = {}
    train_prog = utils.ProgressTimer(prefix="\tTraining  ")
    train_prog.tic(len(scene))

    for s, e in zip(chunk_indices[:-1], chunk_indices[1:]):

        I = range(s, e)
        E = flow_match._get_extrinsics(scene, indices=I)
        cd_maps = change_maps[s:e]

        # preprocess
        func_1 = flow_match._get_image_point_maps
        func_2 = flow_match._get_outdated_lidar_point_maps
        img_ptms = func_1(scene, method=method, indices=I)
        lid_ptms = func_2(scene, indices=I)

        func = flow_match._transform_from_world_to_camera
        img_ptms = func(img_ptms, E)
        lid_ptms = func(lid_ptms, E)

        if replace_w_colmap:
            alt_ptms = func_1(scene, method="colmap", indices=I)
            alt_ptms = func(alt_ptms, E)
            lid_ptms[cd_maps] = alt_ptms[cd_maps]
            cd_maps = np.zeros_like(cd_maps, dtype=bool)

        valids = flow_match._valid_maps(img_ptms, lid_ptms)
        valids &= ~cd_maps

        dist = flow_match._dists_between_point_maps(img_ptms, lid_ptms)
        dist_thre = np.percentile(dist[valids], percentile_thre)
        valids &= dist < dist_thre

        # training
        dst_xyzs = lid_ptms[valids] / scale
        src_xyzs = img_ptms[valids] / scale
        src_conds = np.empty((len(src_xyzs), 0), dtype=np.float64)

        utils_torch.seed_everything(seed=123)
        model = pcd_refinement.SimpleFlow(dim=3, cond=0, h=64)
        model, losses = flow_match.train_flow_model_from_xyzs(
            model,
            dst_xyzs,
            src_xyzs,
            src_conds,
        )
        train_models[(s, e)] = model
        train_prog.toc(e - s)

    print("\tTraining takes", train_prog.total_seconds, "seconds")

    ################################################################
    refined_img_ptms = []
    infer_prog = utils.ProgressTimer(prefix="\tInference ")
    infer_prog.tic(len(scene))

    for s, e in zip(chunk_indices[:-1], chunk_indices[1:]):

        I = range(s, e)
        E = flow_match._get_extrinsics(scene, indices=I)

        # preprocess
        func = flow_match._get_image_point_maps
        img_ptms = func(scene, method=method, indices=I)

        func = flow_match._transform_from_world_to_camera
        img_ptms = func(img_ptms, E)

        valids = flow_match._valid_maps(img_ptms)

        # inference
        src_xyzs = img_ptms[valids] / scale
        src_conds = np.empty((len(src_xyzs), 0), dtype=np.float64)
        dst_xyzs = flow_match.inference_flow_model_from_xyzs(
            train_models[(s, e)],
            src_xyzs,
            src_conds,
        )

        if laplacian_regularize:

            if replace_w_colmap:
                _cd_maps = np.zeros_like(change_maps[s:e], dtype=bool)
            else:
                _cd_maps = change_maps[s:e]

            _dst_ptms = np.full_like(img_ptms, np.nan)
            _dst_ptms[valids] = dst_xyzs

            _dst_xyzs = []
            for i in range(e - s):

                _dst = flow_match.regularize_flow_by_neighbors(
                    img_ptms[i],
                    _dst_ptms[i],
                    _cd_maps[i],
                    valids[i],
                )
                _dst_xyzs.append(_dst)
            dst_xyzs = np.stack(_dst_xyzs)[valids]

        func = flow_match._transform_from_camera_to_world
        refined_img_ptm = np.full_like(img_ptms, np.nan)
        refined_img_ptm[valids] = dst_xyzs * scale
        refined_img_ptm = func(refined_img_ptm, E)
        refined_img_ptms.append(refined_img_ptm)
        infer_prog.toc(e - s)

    refined_img_ptms = np.concatenate(refined_img_ptms, axis=0)
    print("\tInference takes", infer_prog.total_seconds, "seconds")

    ################################################################
    _methods = ["vggt", "mapany"]
    abs_func = evaluation.get_visible_cd_valid_pixels_masks
    rel_func = evaluation.get_matched_cd_pixel_pairs_from_one_scene
    abs_masks = abs_func(scene, methods=_methods)
    rel_index = rel_func(scene, methods=_methods)

    gt_ptms = flow_match._get_updated_lidar_point_maps(scene)
    abs_func = evaluation._absolute_error
    rel_func = evaluation._relative_error_for_one_scene
    abs_errors = abs_func(refined_img_ptms, gt_ptms, abs_masks)
    rel_errors = rel_func(refined_img_ptms, gt_ptms, rel_index)

    func = evaluation.map_errors_to_percentiles
    abs_errors = func(abs_errors)
    rel_errors = func(rel_errors)

    return (
        abs_errors,
        rel_errors,
        train_prog.total_seconds,
        infer_prog.total_seconds,
    )


def main(args):

    pair_file = args.pair_file
    export = args.export

    abs_accs = {}
    rel_pres = {}
    train_times = {}
    infer_times = {}

    pairs = dataset.list_val_pairs(pair_file)
    for n, (scene_id, version) in enumerate(pairs):

        print(f"\t\tProcess {n} {scene_id[:8]}.{version}")

        outputs = refine_one_scene(args, scene_id, version)
        abs_errors = outputs[0]
        rel_errors = outputs[1]
        train_time = outputs[2]
        infer_time = outputs[3]

        abs_accs[(scene_id, version)] = abs_errors
        rel_pres[(scene_id, version)] = rel_errors
        train_times[(scene_id, version)] = train_time
        infer_times[(scene_id, version)] = infer_time

    details = {
        "abs_acc": abs_accs,
        "rel_pre": rel_pres,
        "train_t": train_times,
        "infer_t": infer_times,
    }
    with open(export + ".pkl", "wb") as fd:
        pickle.dump(details, fd)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("pair_file", type=str)
    parser.add_argument("method", type=str)
    parser.add_argument("--replace_w_colmap", action="store_true")
    parser.add_argument("--laplacian_regularize", action="store_true")
    parser.add_argument("--cd_cached_dir", type=str, default="NULL")
    parser.add_argument("--export", type=str, default=".cache")
    args = parser.parse_args()

    main(args)
