import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch
import torch.nn as nn

# https://github.com/facebookresearch/flow_matching
import flow_matching.solver

# https://github.com/ChadLin9596/python_utils
import py_utils.utils
import py_utils.utils_img

###########
# TRAINER #
###########


def train_flow_model_from_xyzs(
    model,
    dst_xyzs,
    src_xyzs,
    src_conds=None,
    # training
    lr=1e-4,
    epoch=300,
    sample=10000,
    # misc
    verbose=False,
    prefix="",
    device="cuda",
):

    if src_conds is None:
        src_conds = np.empty((len(src_xyzs), 0), dtype=np.float32)

    sample = min(sample, len(src_conds))

    model = model.train().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    loss_fn = nn.MSELoss(reduction="sum")

    losses = []
    prog = py_utils.utils.ProgressTimer(prefix=prefix, verbose=verbose)
    prog.tic(epoch)

    for _ in range(epoch):

        I = np.random.randint(low=0, high=len(src_xyzs), size=sample)  # (N,)
        t = np.random.rand(len(I))[:, None]  # (N, 1)

        con = src_conds[I]

        t_src = torch.from_numpy(src_xyzs[I]).to(device).float()
        t_dst = torch.from_numpy(dst_xyzs[I]).to(device).float()
        t_con = torch.from_numpy(con).to(device).float()
        t_t = torch.from_numpy(t).to(device).float()

        t_dx = t_dst - t_src
        t_src = (1 - t_t) * t_src + t_t * t_dst

        optimizer.zero_grad()
        t_v = model(t=t_t, x=t_src, c=t_con)
        loss = loss_fn(t_v, t_dx)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        prog.toc()

    del optimizer, t_src, t_dst, t_con, t_t, t_dx, t_v, loss
    torch.cuda.empty_cache()

    return model, losses


def train_flow_model_from_noise(
    model,
    dst_xyzs,
    src_conds,
    lr=1e-4,
    epoch=300,
    sample=10000,
    verbose=False,
    prefix="",
    device="cuda",
):

    N = len(src_conds)
    sample = min(sample, N)

    model = model.train().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr)
    loss_fn = nn.MSELoss(reduction="sum")

    losses = []
    prog = py_utils.utils.ProgressTimer(prefix=prefix, verbose=verbose)
    prog.tic(epoch)

    for _ in range(epoch):

        I = np.random.randint(low=0, high=N, size=sample)  # (N,)
        t = np.random.rand(len(I))[:, None]  # (N, 1)

        con = src_conds[I]

        src = np.random.normal(size=(len(I), 3))
        t_src = torch.from_numpy(src).to(device).float()
        t_dst = torch.from_numpy(dst_xyzs[I]).to(device).float()
        t_con = torch.from_numpy(con).to(device).float()
        t_t = torch.from_numpy(t).to(device).float()

        t_dx = t_dst - t_src
        t_src = (1 - t_t) * t_src + t_t * t_dst

        optimizer.zero_grad()
        t_v = model(t=t_t, x=t_src, c=t_con)
        loss = loss_fn(t_v, t_dx)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        prog.toc()

    del optimizer, t_src, t_dst, t_con, t_t, t_dx, t_v, loss
    torch.cuda.empty_cache()

    return model, losses


##############
# Inferencer #
##############


def inference_flow_model_from_xyzs(
    model,
    src_xyzs,
    src_conds=None,
    steps=1,
    method="midpoint",
    device="cuda",
):

    if src_conds is None:
        src_conds = np.empty((len(src_xyzs), 0), dtype=np.float32)

    model = model.eval().to(device)
    solver = flow_matching.solver.ODESolver(velocity_model=model)

    kwargs = {
        "x_init": torch.from_numpy(src_xyzs).to(device).float(),
        "c": torch.from_numpy(src_conds).to(device).float(),
        "method": method,
        "step_size": 1 / steps,
    }
    dst_xyz = solver.sample(**kwargs).cpu().numpy()

    return dst_xyz


def inference_flow_model_from_noise(
    src_conds,
    model,
    steps=1,
    method="midpoint",
    device="cuda",
):

    model = model.eval().to(device)
    solver = flow_matching.solver.ODESolver(velocity_model=model)

    src_xyzs = np.random.normal(size=(len(src_conds), 3))
    kwargs = {
        "x_init": torch.from_numpy(src_xyzs).to(device).float(),
        "c": torch.from_numpy(src_conds).to(device).float(),
        "method": method,
        "step_size": 1 / steps,
    }
    dst_xyz = solver.sample(**kwargs).cpu().numpy()

    return dst_xyz


############
# Wrappers #
############

# fmt: off
_IMG_METHOD_MAP = {
    "mapany": lambda scene, i: scene.get_mapany_xyz(i),
    "colmap": lambda scene, i: scene.get_COLMAP_xyz(i),
    "depany": lambda scene, i: scene.get_DA_xyz(i),
    "vggt":   lambda scene, i: scene.get_VGGT_xyz(i),
}
# fmt: on


def _get_image_point_maps(scene, method="vggt", indices=None):

    if indices is None:
        indices = list(range(len(scene)))

    func = _IMG_METHOD_MAP[method]

    point_maps = [func(scene, ind) for ind in indices]
    point_maps = np.stack(point_maps)
    return point_maps


def _get_image_rgb_maps(scene, indices=None):

    if indices is None:
        indices = list(range(len(scene)))

    func = scene.get_RGB_img

    rgb_maps = [func(ind) for ind in indices]
    rgb_maps = np.stack(rgb_maps)
    return rgb_maps


def _get_outdated_lidar_point_maps(scene, indices=None):

    if indices is None:
        indices = list(range(len(scene)))

    func = scene.get_visible_edited_lidar_sweeps_xyz

    point_maps = [func(ind, ratio=1.0) for ind in indices]
    point_maps = np.stack(point_maps)
    return point_maps


def _get_updated_lidar_point_maps(scene, indices=None):

    if indices is None:
        indices = list(range(len(scene)))

    func = scene.get_visible_origin_lidar_sweeps_xyz

    point_maps = [func(ind, ratio=1.0) for ind in indices]
    point_maps = np.stack(point_maps)
    return point_maps


def _get_extrinsics(scene, indices=None):

    if indices is None:
        indices = list(range(len(scene)))

    func = scene.get_extrinsic

    point_maps = [func(ind) for ind in indices]
    point_maps = np.stack(point_maps)
    return point_maps


def _transform_from_world_to_camera(point_maps, extrinsics):

    B, _, _, _ = point_maps.shape
    assert len(extrinsics) == B

    func = py_utils.utils_img._trans_from_world_to_camera_on_point_map

    _point_maps = [func(i, j) for i, j in zip(point_maps, extrinsics)]
    _point_maps = np.stack(_point_maps)
    return _point_maps


def _transform_from_camera_to_world(point_maps, extrinsics):

    B, _, _, _ = point_maps.shape
    assert len(extrinsics) == B

    func = py_utils.utils_img._trans_from_camera_to_world_on_point_map

    _point_maps = [func(i, j) for i, j in zip(point_maps, extrinsics)]
    _point_maps = np.stack(_point_maps)
    return _point_maps


def _dists_between_point_maps(A_point_maps, B_point_maps):

    D = A_point_maps - B_point_maps
    D = np.sqrt(np.sum(D**2, axis=-1))
    return D


def _valid_maps(*point_maps):

    if isinstance(point_maps, np.ndarray):
        valid = np.all(np.isfinite(point_maps), axis=-1)
        return valid

    B, H, W, _ = point_maps[0].shape
    valid = np.ones((B, H, W), dtype=bool)
    for point_map in point_maps:
        valid &= np.all(np.isfinite(point_map), axis=-1)
    return valid


###################
# Post-Processing #
###################


def build_grid_laplacian(valid_mask, ref_xyz, edge_sigma=0.5):

    H, W = valid_mask.shape
    idx = np.full((H, W), -1, dtype=np.int64)
    idx[valid_mask] = np.arange(np.sum(valid_mask))

    rows, cols, weights = [], [], []

    def add_edges(d_row, d_col):

        row_0, col_0 = np.where(valid_mask)
        row_1 = row_0 + d_row
        col_1 = col_0 + d_col

        ok = (row_1 >= 0) & (row_1 < H)
        ok &= (col_1 >= 0) & (col_1 < W)

        row_0 = row_0[ok]
        row_1 = row_1[ok]
        col_0 = col_0[ok]
        col_1 = col_1[ok]

        ok = valid_mask[row_1, col_1]

        row_0 = row_0[ok]
        row_1 = row_1[ok]
        col_0 = col_0[ok]
        col_1 = col_1[ok]

        _I = idx[row_0, col_0]
        _J = idx[row_1, col_1]
        _D = ref_xyz[row_0, col_0] - ref_xyz[row_1, col_1]
        _D = np.sum(_D**2, axis=-1)
        _W = np.exp(-_D / (2 * edge_sigma**2))

        rows.append(_I)
        cols.append(_J)
        weights.append(_W)

        rows.append(_J)
        cols.append(_I)
        weights.append(_W)

    add_edges(0, 1)
    add_edges(1, 0)

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    weights = np.concatenate(weights)

    N = valid_mask.sum()
    sparse_W = scipy.sparse.coo_array((weights, (rows, cols)), shape=(N, N))
    sparse_W = sparse_W.tocsr()

    deg = sparse_W.sum(axis=1)
    L = scipy.sparse.diags_array(deg) - sparse_W
    return L


def regularize_flow_by_neighbors(
    src_point_map,
    dst_point_map,
    changed_map,
    valid_mask,
    lam=5.0,
    changed_weight=0.15,
    unchanged_weight=1.0,
    edge_sigma=0.5,
):
    L = build_grid_laplacian(valid_mask, src_point_map, edge_sigma)

    W = np.where(changed_map[valid_mask], changed_weight, unchanged_weight)
    W = scipy.sparse.diags(W)

    A = (W + lam * L).tocsc()
    F = dst_point_map[valid_mask]  # (N, 3)
    b = W @ F

    solve = scipy.sparse.linalg.factorized(A)
    D = np.stack([solve(b[:, c]) for c in range(3)], axis=-1)

    refined = dst_point_map.copy()
    refined[valid_mask] = D
    return refined
