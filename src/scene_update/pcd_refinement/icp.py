import numpy as np

# https://github.com/ChadLin9596/python_utils
import py_utils.utils as utils
import py_utils.icp as icp


def corrected_by_icp(
    lidar_point_maps,
    image_point_maps,
    changed_maps,
    max_iteration=20,
    max_distance=3.0,
    verbose=True,
):

    B, H, W, C = np.shape(lidar_point_maps)

    prog = utils.ProgressTimer(verbose=verbose)
    prog.tic(B)

    transformed_image_point_maps = []

    for i in range(B):

        src = image_point_maps[i]
        dst = lidar_point_maps[i]

        valid = np.all(np.isfinite(src), axis=-1)
        valid &= np.all(np.isfinite(dst), axis=-1)
        valid &= ~changed_maps[i]

        if not np.any(valid):
            transformed_image_point_maps.append(src)
            prog.toc()
            continue

        R, t = icp.iterative_closest_point(
            src[valid],
            dst[valid],
            max_iterations=max_iteration,
            max_distance=max_distance,
            verbose=False,
        )

        valid = np.all(np.isfinite(src), axis=-1)
        transformed_image_point_map = np.full((H, W, 3), np.nan)
        transformed_image_point_map[valid] = src[valid] @ R.T + t
        transformed_image_point_maps.append(transformed_image_point_map)

        prog.toc()

    transformed_image_point_maps = np.stack(transformed_image_point_maps)
    return transformed_image_point_maps


def corrected_by_zplane_icp(
    lidar_point_maps,
    image_point_maps,
    changed_maps,
    max_iteration=20,
    max_distance=3.0,
    verbose=True,
):

    B, H, W, C = np.shape(lidar_point_maps)

    prog = utils.ProgressTimer(verbose=verbose)
    prog.tic(B)

    transformed_image_point_maps = []

    for i in range(B):

        src = image_point_maps[i]
        dst = lidar_point_maps[i]

        valid = np.all(np.isfinite(src), axis=-1)
        valid &= np.all(np.isfinite(dst), axis=-1)
        valid &= ~changed_maps[i]

        if not np.any(valid):
            transformed_image_point_maps.append(src)
            prog.toc()
            continue

        R, t = icp.iterative_closest_point_yaw(
            src[valid],
            dst[valid],
            max_iterations=max_iteration,
            max_distance=max_distance,
            verbose=False,
        )

        valid = np.all(np.isfinite(src), axis=-1)
        transformed_image_point_map = np.full((H, W, 3), np.nan)
        transformed_image_point_map[valid] = src[valid] @ R.T + t
        transformed_image_point_maps.append(transformed_image_point_map)

        prog.toc()

    transformed_image_point_maps = np.stack(transformed_image_point_maps)
    return transformed_image_point_maps
