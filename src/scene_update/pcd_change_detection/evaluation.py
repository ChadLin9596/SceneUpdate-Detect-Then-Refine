import itertools
import time

import numpy as np
import torch

# https://github.com/ChadLin9596/python_utils
import py_utils.utils
import py_utils.utils_torch

# https://github.com/ChadLin9596/SceneEdited-Dataset
import scene_edited_dataset as dataset

# https://github.com/ChadLin9596/ScenePoint-ETK
import scene_point_etk.evaluation as evaluation


def inference(
    data_loader,
    model,
    add_prob=0.5,
    del_prob=0.5,
    ignore_unchange_pair=False,
    dry_run=False,
    verbose=False,
):

    model.eval()
    device = py_utils.utils_torch.get_model_device(model)

    results = {
        "indices": [],  # list of integer
        "deletion": [],  # list of (N, 3) integer array (voxels)
        "addition": [],  # list of (M, 3) integer array (voxels)
    }

    prog = py_utils.utils.ProgressTimer(verbose=verbose)
    prog.tic(len(data_loader))

    for data in data_loader:

        labels = data["label"].to(device)
        if ignore_unchange_pair and torch.all(labels == 0):
            continue

        with torch.no_grad():
            # fmt: off
            outputs = model({
                "feat":           data["feat"].to(device),
                "coord":          data["coord"].to(device),
                "grid_coord":     data["grid_coord"].to(device),
                "offset":         data["offset"].to(device),
                "original_coord": data["original_coord"],
            })
            # fmt: on

        results["indices"].extend(data["indices"])
        for vox_1, prob_1, vox_2, prob_2 in outputs:
            M1 = prob_1[:, 1] > del_prob
            M2 = prob_2[:, 1] > add_prob
            results["deletion"].append(vox_1[M1])
            results["addition"].append(vox_2[M2])

        prog.toc()
        if dry_run:
            break

    return results


def evaluate_single_scene(
    model,
    # data options
    scene_id,
    version,
    # data loader options
    wrapper=None,
    feat_choice=None,
    method="vggt",
    # inference options
    add_prob=0.5,
    del_prob=0.5,
    batch_size=1,
    ignore_unchange_pair=False,
    # other options
    dry_run=False,
    verbose=False,
):

    eval_start_time = time.time()

    scene = dataset.SingleScene(scene_id, version)

    if not callable(wrapper):
        wrapper = dataset.LidarImageCDWrapper

    _scene = wrapper(
        scene,
        method=method,
        feat_choice=feat_choice,
        shift_range=[0, 0, 0],  # no shift
        rotation_ks=[0],  # no rotate
    )
    collate_fn = dataset.make_PTF_collate_fn()
    data_loader = torch.utils.data.DataLoader(
        _scene,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    ##### Inference & Post-Processing #####
    results = inference(
        data_loader,
        model,
        add_prob=add_prob,
        del_prob=del_prob,
        ignore_unchange_pair=ignore_unchange_pair,
        dry_run=dry_run,
        verbose=verbose,
    )

    voxel_size = scene.voxel_size
    add_voxels = np.vstack(results["addition"])
    add_voxels = np.unique(add_voxels, axis=0)

    del_voxels = np.vstack(results["deletion"])
    del_voxels = np.unique(del_voxels, axis=0)

    ##### EVALUATION #####
    voxel_size = scene.voxel_size
    gt_add_voxels = scene.deleted_vox_center() // voxel_size
    gt_del_voxels = scene.added_vox_center() // voxel_size

    metric_results = {
        "scene id": scene_id,
        "version": version,
        "add": {
            "class-0.5": {},  # exact voxel match
            "class-1.8": {},  # sqrt(1^2 + 1^2 + 1^2) = 1.73
            "class-3.5": {},  # sqrt(2^2 + 2^2 + 2^2) = 3.46
        },
        "del": {
            "class-0.5": {},
            "class-1.8": {},
            "class-3.5": {},
        },
    }

    f = evaluation.voxel_classification_metrics

    r1 = f(add_voxels, gt_add_voxels, threshold=0.5)
    r2 = f(add_voxels, gt_add_voxels, threshold=1.8)
    r3 = f(add_voxels, gt_add_voxels, threshold=3.5)

    metric_results["add"]["class-0.5"].update(r1)
    metric_results["add"]["class-1.8"].update(r2)
    metric_results["add"]["class-3.5"].update(r3)

    r1 = f(del_voxels, gt_del_voxels, threshold=0.5)
    r2 = f(del_voxels, gt_del_voxels, threshold=1.8)
    r3 = f(del_voxels, gt_del_voxels, threshold=3.5)

    metric_results["del"]["class-0.5"].update(r1)
    metric_results["del"]["class-1.8"].update(r2)
    metric_results["del"]["class-3.5"].update(r3)

    eval_end_time = time.time()
    elapsed_time = eval_end_time - eval_start_time
    return metric_results, elapsed_time


def evaluate(
    model,
    # data options
    scene_ids_version_pairs,
    # augmentation options
    wrappers=[dataset.LidarImageCDWrapper],
    feat_choice=None,
    method="vggt",
    batch_size=1,
    ignore_unchange_pair=False,
    # other options
    dry_run=False,
    verbose=False,
):

    all_metric_results = []
    all_time_results = []

    for wrapper in wrappers:

        for scene_id, version in scene_ids_version_pairs:

            metric_results, time_results = evaluate_single_scene(
                model,
                scene_id,
                version,
                wrapper=wrapper,
                feat_choice=feat_choice,
                method=method,
                batch_size=batch_size,
                ignore_unchange_pair=ignore_unchange_pair,
                # other options
                dry_run=dry_run,
                verbose=verbose,
            )

            all_metric_results.append(metric_results)
            all_time_results.append(time_results)

    all_results = {
        # addition
        "add-0.5/precision": [],
        "add-0.5/recall": [],
        "add-0.5/f1": [],
        "add-1.8/precision": [],
        "add-1.8/recall": [],
        "add-1.8/f1": [],
        "add-3.5/precision": [],
        "add-3.5/recall": [],
        "add-3.5/f1": [],
        # deletion
        "del-0.5/precision": [],
        "del-0.5/recall": [],
        "del-0.5/f1": [],
        "del-1.8/precision": [],
        "del-1.8/recall": [],
        "del-1.8/f1": [],
        "del-3.5/precision": [],
        "del-3.5/recall": [],
        "del-3.5/f1": [],
    }

    # update classification-based metrics
    keys = ["precision", "recall", "f1"]
    keys = list(itertools.product(["0.5", "1.8", "3.5"], keys))

    for metric_results in all_metric_results:

        for ct, (th, m) in itertools.product(["add", "del"], keys):
            name = f"{ct}-{th}/{m}"
            all_results[name].append(metric_results[ct][f"class-{th}"][m])

    # fmt: off
    average_results = {
        # addition
        "add-0.5/precision":  np.mean(all_results["add-0.5/precision"]),
        "add-0.5/recall":     np.mean(all_results["add-0.5/recall"]),
        "add-0.5/f1":         np.mean(all_results["add-0.5/f1"]),
        "add-1.8/precision":  np.mean(all_results["add-1.8/precision"]),
        "add-1.8/recall":     np.mean(all_results["add-1.8/recall"]),
        "add-1.8/f1":         np.mean(all_results["add-1.8/f1"]),
        "add-3.5/precision":  np.mean(all_results["add-3.5/precision"]),
        "add-3.5/recall":     np.mean(all_results["add-3.5/recall"]),
        "add-3.5/f1":         np.mean(all_results["add-3.5/f1"]),
        # deletion
        "del-0.5/precision":  np.mean(all_results["del-0.5/precision"]),
        "del-0.5/recall":     np.mean(all_results["del-0.5/recall"]),
        "del-0.5/f1":         np.mean(all_results["del-0.5/f1"]),
        "del-1.8/precision":  np.mean(all_results["del-1.8/precision"]),
        "del-1.8/recall":     np.mean(all_results["del-1.8/recall"]),
        "del-1.8/f1":         np.mean(all_results["del-1.8/f1"]),
        "del-3.5/precision":  np.mean(all_results["del-3.5/precision"]),
        "del-3.5/recall":     np.mean(all_results["del-3.5/recall"]),
        "del-3.5/f1":         np.mean(all_results["del-3.5/f1"]),
        # time
        "total_seconds":     np.sum(all_time_results),
    }
    # fmt: on

    return average_results, all_metric_results
