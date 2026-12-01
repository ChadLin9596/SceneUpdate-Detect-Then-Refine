import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import wandb

# https://github.com/ChadLin9596/python_utils
import py_utils.utils
import py_utils.utils_torch

# https://github.com/ChadLin9596/SceneEdited-Dataset
import scene_edited_dataset as datasets

# this repo
import scene_update.pcd_change_detection as models
import scene_update.pcd_change_detection.evaluation as evaluation

import helper


def train_one_epoch(
    dataloader,
    model,
    optimizer,
    loss_fn,
    show_loss=False,
    show_progress=True,
):

    N = len(dataloader)
    prog = py_utils.utils.ProgressTimer(verbose=show_progress)
    prog.tic(N)

    total_losses = []

    model.train()
    device = next(model.parameters()).device

    for ind, data in enumerate(dataloader):

        model_verbose = (ind == 0) and show_loss
        if model_verbose:
            helper.xprint("")

        optimizer.zero_grad()
        logits = model(data)
        total_loss = loss_fn(logits, data["label"].to(device))
        total_losses.append(total_loss.item())
        total_loss.backward()
        optimizer.step()

        prog.toc()

        if show_loss:
            msg = f"loss : {total_loss:.4f}"
            helper.xprint(msg)

        if helper._dry:
            break

    return total_losses, prog.total_seconds


def evaluate(model, args):

    val_add_pairs = args["dataset"]["val-add-pairs-file"]
    val_del_pairs = args["dataset"]["val-del-pairs-file"]
    val_add_pairs = datasets.list_val_pairs(val_add_pairs)
    val_del_pairs = datasets.list_val_pairs(val_del_pairs)

    add_results, all_add_results = {}, {}
    del_results, all_del_results = {}, {}

    feat_choice = args["dataset"].get("feat_choice", None)
    batch_size = args["evaluation"].get("batch_size", 1)
    method = args["evaluation"].get("method", "vggt")

    add_r, all_add_r = evaluation.evaluate(
        model,
        val_add_pairs,
        # data loader options
        wrappers=[helper.DataWrapper],
        feat_choice=feat_choice,
        method=method,
        batch_size=batch_size,
        ignore_unchange_pair=True,
        dry_run=helper._dry,
        verbose=helper._verbose,
    )

    del_r, all_del_r = evaluation.evaluate(
        model,
        val_del_pairs,
        # data loader options
        wrappers=[helper.DataWrapper],
        feat_choice=feat_choice,
        method=method,
        batch_size=batch_size,
        ignore_unchange_pair=True,
        dry_run=helper._dry,
        verbose=helper._verbose,
    )

    add_results["val.add"] = add_r
    del_results["val.del"] = del_r
    all_add_results["val.add"] = all_add_r
    all_del_results["val.del"] = all_del_r

    return add_results, all_add_results, del_results, all_del_results


def main(args):

    ####### Model Configs ########

    model = models.get_model("ME_CPT")
    model = model.to(helper._device)
    model = model.train()

    ####### Dataset Configs ########

    feat_choice = args["dataset"].get("feat_choice", None)
    shift_range = args["dataset"].get("shift_range", [0, 0, 0])
    rotation_ks = args["dataset"].get("rotation_ks", [0, 1, 2, 3])

    pairs = datasets.list_train_pairs(args["dataset"]["train-pairs-file"])

    train_scenes = []
    for scene_id, version in pairs:
        scene = datasets.SingleScene(scene_id, version)

        for cd_label, method in args["dataset"]["wrapper_choices"]:

            wrapped_scene = helper.DataWrapper(
                scene,
                method=method,
                feat_choice=feat_choice,
                cd_label_strategy=cd_label,
                shift_range=shift_range,
                rotation_ks=rotation_ks,
            )
            train_scenes.append(wrapped_scene)

    N = args["dataset"]["samples_per_epoch"]
    D = torch.utils.data.ConcatDataset(train_scenes)
    S = torch.utils.data.RandomSampler(D, num_samples=N)
    B = args["dataset"]["batch-size"]
    W = args["dataset"]["num-workers"]
    F = datasets.make_PTF_collate_fn()

    train_loader = torch.utils.data.DataLoader(
        D,
        sampler=S,
        batch_size=B,
        num_workers=W,
        collate_fn=F,
    )

    ####### Optimizer & Scheduler Configs ########

    optimizer = helper.get_optimizer(args["optimizer"], model)
    scheduler = helper.get_scheduler(args["scheduler"], optimizer)

    ####### Criteria ########

    weight = torch.tensor(args["loss"]["weights"]).float()
    weight = weight.to(helper._device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    ####### Training Loop ########

    # score used to save checkpoints for further stages
    best_add_f1 = 0.0
    best_del_f1 = 0.0
    best_all_f1 = 0.0

    for epoch in range(args["scheduler"]["total-epochs"]):

        show_loss = (epoch == 0) and helper._verbose
        utctime = py_utils.utils.get_utc_time()

        helper.xprint(f"===== running epoch {epoch} =====")
        helper.xprint(utctime)

        logs = {"epoch": epoch}

        ####### Train ########

        losses, train_time = train_one_epoch(
            train_loader,
            model,
            optimizer,
            loss_fn,
            show_loss=show_loss,
            show_progress=not show_loss and helper._verbose,
        )
        scheduler.step()

        occ_loss = np.mean(losses)
        logs["loss/occ"] = occ_loss
        logs["time/train"] = train_time
        logs["optim/learning_rate"] = optimizer.param_groups[0]["lr"]
        logs["optim/epoch"] = epoch

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "args": args,
        }

        save_freq = args["checkpoints"].get("save-freq", 0)
        if (save_freq > 0) and ((epoch + 1) % save_freq == 0):
            p = os.path.join(output_path, "checkpoints", f"{epoch}.pth")
            torch.save(checkpoint, p)
            helper.xprint(f"  saved {epoch} model to {p}")

        ####### Inference & Logging ########

        eval_cond = (epoch + 1) % args["evaluation"]["freq"] == 0
        eval_cond = helper._dry or eval_cond

        if not eval_cond:
            wandb.log(logs)
            continue

        eval_start = time.time()

        # evaluate at validation set
        outputs = evaluate(model, args)
        add_results, all_add_results = outputs[0], outputs[1]
        del_results, all_del_results = outputs[2], outputs[3]

        eval_elapsed = time.time() - eval_start

        logs["time/inference"] = eval_elapsed

        # logging
        e = str(epoch).zfill(4)
        p_logs = os.path.join(output_path, "logs")
        ps = [
            os.path.join(p_logs, f"eval.{e}.add.average.json"),
            os.path.join(p_logs, f"eval.{e}.add.details.json"),
            os.path.join(p_logs, f"eval.{e}.del.average.json"),
            os.path.join(p_logs, f"eval.{e}.del.details.json"),
        ]
        rs = [
            add_results,
            all_add_results,
            del_results,
            all_del_results,
        ]
        for p, r in zip(ps, rs):
            with open(p, "w") as fd:
                json.dump(r, fd, indent=4)

        ####### Export Checkpoints ########

        _best_add_f1 = 0.0
        _best_del_f1 = 0.0

        for name, results in add_results.items():
            for key, value in results.items():
                if not key.startswith("add"):
                    continue
                logs[f"evaluation/{name}/{key}"] = value

            _best_add_f1 = max(_best_add_f1, results["add-3.5/f1"])

        for name, results in del_results.items():
            for key, value in results.items():
                if not key.startswith("del"):
                    continue
                logs[f"evaluation/{name}/{key}"] = value

            _best_del_f1 = max(_best_del_f1, results["del-3.5/f1"])

        # save the best
        if _best_add_f1 > best_add_f1:
            best_add_f1 = _best_add_f1
            p = os.path.join(output_path, "checkpoints", "best.add.pth")
            torch.save(checkpoint, p)

        if _best_del_f1 > best_del_f1:
            best_del_f1 = _best_del_f1
            p = os.path.join(output_path, "checkpoints", "best.del.pth")
            torch.save(checkpoint, p)

        _best_all_f1 = (_best_add_f1 + _best_del_f1) / 2
        if _best_all_f1 > best_all_f1:
            best_all_f1 = _best_all_f1
            p = os.path.join(output_path, "checkpoints", "best.all.pth")
            torch.save(checkpoint, p)

        wandb.log(logs)
        if helper._dry:
            helper.xprint("logs:", json.dumps(logs, indent=4))
            break

    ####### Export Results after the Last Epoch ########

    p_last = os.path.join(output_path, "checkpoints", "last_model.pth")
    torch.save(checkpoint, p_last)
    helper.xprint(f"saved last model to {p_last}")

    p_last_log = os.path.join(output_path, "logs", "last.eval.json")
    with open(p_last_log, "w") as fd:
        json.dump(logs, fd, indent=4)


if __name__ == "__main__":

    args = helper.parse_args()

    # Initialize the workspace/environment
    env = args["environment"]
    helper.setup_env(**env)

    output_path = helper.setup_output_directory(**args["checkpoints"])
    args["checkpoints"]["output-path"] = output_path
    with open(os.path.join(output_path, "args.json"), "w") as fd:
        json.dump(args, fd, indent=4)

    helper.xprint(json.dumps(args, indent=4))
    wandb.login()
    wandb.init(
        project=args["wandb"]["project"],
        name=args["wandb"]["name"],
        config=args,
        dir=output_path,
    )

    py_utils.utils_torch.seed_everything(helper._seed)

    main(args)
