import functools
import numpy as np
import pptk.kdtree

import py_utils.utils_img

# fmt: off
_IMG_METHOD_MAP = {
    "mapany": lambda scene, i: scene.get_mapany_xyz(i),
    "colmap": lambda scene, i: scene.get_COLMAP_xyz(i),
    "depany": lambda scene, i: scene.get_DA_xyz(i),
    "vggt":   lambda scene, i: scene.get_VGGT_xyz(i),
}
# fmt: on


def _common_valid_mask(scene, idx, methods):

    valid = np.ones(scene.get_figsize(idx), dtype=bool)
    for method in methods:
        xyz = _IMG_METHOD_MAP[method](scene, idx)  # (H, W, 3)
        valid &= np.all(np.isfinite(xyz), axis=-1)  # (H, W)
    return valid


def _nearest_indices(src, dst, K=1, dmax=0.2):

    tree = pptk.kdtree._build(dst)
    Js = pptk.kdtree._query(tree, src, k=K, dmax=dmax)
    J = np.hstack(Js)
    I = np.hstack([np.repeat(n, len(j)) for n, j in enumerate(Js)])
    return I, J


####################################
# Pixel Sampler for Absolute Error #
####################################


def _get_one_visible_valid_pixel_mask(
    scene,
    idx,
    lid_reproj_ratio=1.0,
    dilate_iteration=0,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    valid = _common_valid_mask(scene, idx, methods)
    invalid = py_utils.utils_img.binary_dilation(~valid, dilate_iteration)
    valid = ~invalid

    kwargs = {"ratio": lid_reproj_ratio}
    o_lid_xyz = scene.get_visible_origin_lidar_sweeps_xyz(idx, **kwargs)
    valid &= np.all(np.isfinite(o_lid_xyz), axis=-1)

    return valid


def _get_one_visible_cd_valid_pixels_mask(
    scene,
    idx,
    lid_reproj_ratio=0.1,
    dilate_iteration=10,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    valid = _common_valid_mask(scene, idx, methods)
    invalid = py_utils.utils_img.binary_dilation(~valid, dilate_iteration)
    valid = ~invalid

    kwargs = {"ratio": lid_reproj_ratio}
    o_lid_xyz = scene.get_visible_origin_lidar_sweeps_xyz(idx, **kwargs)
    e_lid_xyz = scene.get_visible_edited_lidar_sweeps_xyz(idx, **kwargs)

    valid &= np.all(np.isfinite(o_lid_xyz), axis=-1)
    cd_valid = np.any(o_lid_xyz != e_lid_xyz, axis=-1)
    cd_valid = cd_valid & valid

    return cd_valid


def get_visible_valid_pixel_masks(
    scene,
    lid_reproj_ratio=1.0,
    dilate_iteration=0,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    func = _get_one_visible_valid_pixel_mask
    kws = {
        "lid_reproj_ratio": lid_reproj_ratio,
        "dilate_iteration": dilate_iteration,
        "methods": methods,
    }

    getter = functools.partial(func, scene, **kws)
    masks = np.stack([getter(i) for i in range(len(scene))])
    return masks


def get_visible_cd_valid_pixels_masks(
    scene,
    lid_reproj_ratio=0.1,
    dilate_iteration=10,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    func = _get_one_visible_cd_valid_pixels_mask
    kws = {
        "lid_reproj_ratio": lid_reproj_ratio,
        "dilate_iteration": dilate_iteration,
        "methods": methods,
    }

    getter = functools.partial(func, scene, **kws)
    masks = np.stack([getter(i) for i in range(len(scene))])
    return masks


####################################
# Pixel Sampler for Relative Error #
####################################


def _get_matched_pixel_pairs_between_two_imgs(
    scene_i,
    scene_j,
    i_ind,
    j_ind,
    # nearest indices
    K=1,
    dmax=0.2,
    # visible pixel
    lid_reproj_ratio=1.0,
    dilate_iteration=0,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    kwargs = {
        "lid_reproj_ratio": lid_reproj_ratio,
        "dilate_iteration": dilate_iteration,
        "methods": methods,
    }
    func = _get_one_visible_valid_pixel_mask
    v_i = func(scene_i, i_ind, **kwargs)
    v_j = func(scene_j, j_ind, **kwargs)

    if not np.any(v_i) or not np.any(v_j):
        return np.empty((0, 2), np.int64), np.empty((0, 2), np.int64)

    kwargs = {"ratio": lid_reproj_ratio}
    lid_i = scene_i.get_visible_origin_lidar_sweeps_xyz(i_ind, **kwargs)
    lid_j = scene_j.get_visible_origin_lidar_sweeps_xyz(j_ind, **kwargs)

    H, W = np.shape(lid_i)[:2]
    img_index = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    img_index = np.dstack(img_index)  # (H, W, 2)

    I1, J1 = _nearest_indices(lid_i[v_i], lid_j[v_j], K=K, dmax=dmax)
    J2, I2 = _nearest_indices(lid_j[v_j], lid_i[v_i], K=K, dmax=dmax)

    I = np.vstack([img_index[v_i][I1], img_index[v_i][I2]])
    J = np.vstack([img_index[v_j][J1], img_index[v_j][J2]])
    return I, J


def _get_matched_cd_pixel_pair_between_two_imgs(
    scene_i,
    scene_j,
    i_ind,
    j_ind,
    # nearest indices
    K=1,
    dmax=0.2,
    # visible pixel
    lid_reproj_ratio=0.1,
    dilate_iteration=10,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    kwargs = {
        "lid_reproj_ratio": lid_reproj_ratio,
        "methods": methods,
        "dilate_iteration": dilate_iteration,
    }
    func = _get_one_visible_cd_valid_pixels_mask
    v_i = func(scene_i, i_ind, **kwargs)
    v_j = func(scene_j, j_ind, **kwargs)

    if not np.any(v_i) or not np.any(v_j):
        return np.empty((0, 2), np.int64), np.empty((0, 2), np.int64)

    kwargs = {"ratio": lid_reproj_ratio}
    lid_i = scene_i.get_visible_origin_lidar_sweeps_xyz(i_ind, **kwargs)
    lid_j = scene_j.get_visible_origin_lidar_sweeps_xyz(j_ind, **kwargs)

    H, W = np.shape(lid_i)[:2]
    img_index = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    img_index = np.dstack(img_index)

    I1, J1 = _nearest_indices(lid_i[v_i], lid_j[v_j], K=K, dmax=dmax)
    J2, I2 = _nearest_indices(lid_j[v_j], lid_i[v_i], K=K, dmax=dmax)

    I = np.vstack([img_index[v_i][I1], img_index[v_i][I2]])
    J = np.vstack([img_index[v_j][J1], img_index[v_j][J2]])
    return I, J


def get_matched_pixel_pairs_from_one_scene(
    scene,
    K=1,
    dmax=0.2,
    lid_reproj_ratio=1.0,
    dilate_iteration=0,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    results = {}

    indices = np.arange(len(scene))
    for i, j in zip(indices[:-1], indices[1:]):

        I, J = _get_matched_pixel_pairs_between_two_imgs(
            scene,
            scene,
            i,
            j,
            K=K,
            dmax=dmax,
            lid_reproj_ratio=lid_reproj_ratio,
            dilate_iteration=dilate_iteration,
            methods=methods,
        )

        results[(i, j)] = I, J
    return results


def get_matched_cd_pixel_pairs_from_one_scene(
    scene,
    K=1,
    dmax=0.2,
    lid_reproj_ratio=0.1,
    dilate_iteration=10,
    methods=["mapany", "colmap", "depany", "vggt"],
):

    results = {}

    indices = np.arange(len(scene))
    for i, j in zip(indices[:-1], indices[1:]):

        I, J = _get_matched_cd_pixel_pair_between_two_imgs(
            scene,
            scene,
            i,
            j,
            K=K,
            dmax=dmax,
            lid_reproj_ratio=lid_reproj_ratio,
            dilate_iteration=dilate_iteration,
            methods=methods,
        )

        results[(i, j)] = I, J
    return results


##################
# Absolute Error #
##################


def _absolute_error(
    predicted_point_maps,  # (N, H, W, 3)
    ground_truth_point_maps,  # (N, H, W, 3)
    valid_masks,  # (N, H, W)
):

    A = predicted_point_maps[valid_masks]
    B = ground_truth_point_maps[valid_masks]
    D = A - B
    D = np.sqrt(np.sum(D**2, axis=-1))
    return D


##################
# Relative Error #
##################


def _relative_error_for_one_scene(
    predicted_point_maps,  # (N, H, W, 3)
    ground_truth_point_maps,  # (N, H, W, 3)
    relative_indices,  # {(i index, j index): (i pixel coords, j pixel coords)}
):

    dists = []

    for (i, j), (I, J) in relative_indices.items():

        i_img_pts = predicted_point_maps[i]  # (H, W, 3)
        j_img_pts = predicted_point_maps[j]  # (H, W, 3)

        i_lid_pts = ground_truth_point_maps[i]  # (H, W, 3)
        j_lid_pts = ground_truth_point_maps[j]  # (H, W, 3)

        # I: (N, 2), J: (N, 2)
        I_row, I_col = I.T
        J_row, J_col = J.T

        d_img = i_img_pts[I_row, I_col] - j_img_pts[J_row, J_col]
        d_img = np.sqrt(np.sum(d_img**2, axis=-1))

        d_lid = i_lid_pts[I_row, I_col] - j_lid_pts[J_row, J_col]
        d_lid = np.sqrt(np.sum(d_lid**2, axis=-1))

        d = np.abs(d_img - d_lid)
        dists.append(d)

    return np.hstack(dists)


##############
# Percentile #
##############


def map_errors_to_percentiles(errors, resolution=1.0):

    percentiles = np.arange(0, 100 + resolution, resolution)
    return np.percentile(errors, percentiles)
