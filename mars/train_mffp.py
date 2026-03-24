import argparse
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from mars.datasets.sapien_dataset import SAPIENDataset
from mars.models.mffp import MFFP
from mars.utils.config import load_config
from mars.utils.logger import Logger
from mars.utils.metrics import (
    movability_ap,
    orientation_error,
    position_error,
    state_error,
    type_accuracy,
)


# ---------------------------------------------------------------------------
# Correct loss functions
# ---------------------------------------------------------------------------


def direction_loss(u_pred, u_gt):
    """Symmetric angle loss between predicted and GT direction vectors.

    Uses arccos of absolute cosine similarity so that u and -u are treated
    as the same direction.  Returns mean angle in radians.
    """
    cos_sim = torch.sum(u_pred * u_gt, dim=-1).abs().clamp(0.0, 1.0 - 1e-7)
    return torch.acos(cos_sim).mean()


def point_to_line_loss(h_pred, h_gt, u_gt):
    """Point-to-line distance from h_pred to the GT axis (h_gt, u_gt).

    The joint origin is only defined up to translation along the axis, so
    we measure the perpendicular distance rather than raw L1.
    """
    diff = h_pred - h_gt  # (B, 3)
    proj = torch.sum(diff * u_gt, dim=-1, keepdim=True) * u_gt  # (B, 3)
    perp = diff - proj  # (B, 3)
    return torch.sqrt(torch.sum(perp ** 2, dim=-1) + 1e-8).mean()


def direction_error_rad(u_pred, u_gt):
    """Per-sample symmetric angle error in radians."""
    cos_sim = torch.sum(u_pred * u_gt, dim=-1).abs().clamp(0.0, 1.0 - 1e-7)
    return torch.acos(cos_sim)


def point_to_line_distance(h_pred, h_gt, u_gt):
    """Per-sample point-to-line distance to the GT axis."""
    diff = h_pred - h_gt
    proj = torch.sum(diff * u_gt, dim=-1, keepdim=True) * u_gt
    perp = diff - proj
    return torch.sqrt(torch.sum(perp ** 2, dim=-1) + 1e-8)


def movable_sample_mask(mov_gt):
    """Return a per-sample movable mask from point-level movability labels."""
    return mov_gt.reshape(mov_gt.shape[0], -1).amax(dim=1) > 0.5


def masked_mean(values, mask):
    """Mean over the masked samples, or zero when the mask is empty."""
    if mask.any():
        return values[mask].mean()
    return values.new_zeros(())


def compute_e2e_losses(outputs, batch, weights):
    """Compute e2e losses while ignoring static samples for joint targets."""
    mov_gt = batch["movability"]
    type_gt = batch["joint_type"]
    axis_gt = batch["joint_axis"]
    origin_gt = batch["joint_origin"]
    state_gt = batch["joint_state"]

    seed_idx = outputs["seed_indices"]
    mov_gt_seed = torch.gather(mov_gt, 1, seed_idx)
    movable_mask = movable_sample_mask(mov_gt)

    mov_logits = get_sample_movability_logits(outputs)
    mov_targets = sample_movability_targets(mov_gt).to(mov_logits.device)
    loss_mov = balanced_binary_cross_entropy_with_logits(mov_logits, mov_targets)
    loss_type = masked_mean(
        F.cross_entropy(outputs["joint_type"], type_gt, reduction="none"),
        movable_mask,
    )
    loss_ori = masked_mean(
        direction_error_rad(outputs["joint_params"]["u"], axis_gt),
        movable_mask,
    )
    loss_pos = masked_mean(
        point_to_line_distance(outputs["joint_params"]["h"], origin_gt, axis_gt),
        movable_mask,
    )
    loss_state = masked_mean(
        state_error(outputs["joint_params"]["v"], state_gt),
        movable_mask,
    )

    loss = (
        weights["mov"] * loss_mov
        + weights["type"] * loss_type
        + weights["ori"] * loss_ori
        + weights["pos"] * loss_pos
        + weights["state"] * loss_state
    )
    return {
        "loss": loss,
        "loss_mov": loss_mov,
        "loss_type": loss_type,
        "loss_ori": loss_ori,
        "loss_pos": loss_pos,
        "loss_state": loss_state,
        "movable_mask": movable_mask,
    }


def sample_movability_targets(mov_gt):
    """Collapse repeated point labels into one binary target per sample."""
    return movable_sample_mask(mov_gt).float()


def sample_movability_logits(mov_logits):
    """Aggregate per-seed movability logits into one logit per sample."""
    return mov_logits.reshape(mov_logits.shape[0], -1).mean(dim=1)


def get_sample_movability_logits(outputs):
    """Prefer the dedicated sample-level movability head when available."""
    if "sample_movability" in outputs:
        return outputs["sample_movability"].reshape(-1)
    return sample_movability_logits(outputs["movability"].squeeze(-1))


def balanced_binary_cross_entropy_with_logits(logits, targets):
    """Binary cross-entropy with batch-wise positive reweighting when possible."""
    targets = targets.float()
    pos = targets.sum()
    neg = targets.numel() - pos
    if 0 < pos.item() < targets.numel():
        pos_weight = (neg / pos).to(device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
    return F.binary_cross_entropy_with_logits(logits, targets)


def compute_stage1_movability_metrics(outputs, mov_gt):
    """Compute Stage 1 sample-level movability loss and metrics."""
    sample_logits = get_sample_movability_logits(outputs)
    sample_targets = sample_movability_targets(mov_gt).to(sample_logits.device)
    loss = balanced_binary_cross_entropy_with_logits(sample_logits, sample_targets)
    preds = (torch.sigmoid(sample_logits) > 0.5).float()
    correct = (preds == sample_targets).float().sum()
    return {
        "loss": loss,
        "correct": correct,
        "count": sample_targets.numel(),
        "logits": sample_logits,
        "targets": sample_targets,
    }


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def save_checkpoint(model, optimizer, epoch, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        },
        path,
    )


def load_checkpoint(model, path, strict=True):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=strict)
    return ckpt.get("epoch", 0)


def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False


def get_trainable_params(model):
    return [param for param in model.parameters() if param.requires_grad]


def warmup_cosine_lr(epoch, warmup_epochs, total_epochs):
    """Learning-rate multiplier with linear warmup and cosine decay."""
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def resolve_data_root(cfg, stage):
    """Resolve the dataset root for each training stage."""
    data_cfg = cfg["data"]
    stage_root = data_cfg.get(f"stage{stage}_root")
    if stage_root:
        return stage_root

    if stage in {2, 3}:
        movable_root = data_cfg.get("movable_root")
        if movable_root:
            return movable_root

    return data_cfg["root"]


# ---------------------------------------------------------------------------
# End-to-end training (matches original GitHub implementation)
# ---------------------------------------------------------------------------


def train_e2e(model, train_loader, val_loader, cfg, logger, device):
    """End-to-end joint training of all tasks."""
    e2e_cfg = cfg["e2e"]
    total_epochs = e2e_cfg["epochs"]
    warmup_epochs = e2e_cfg.get("warmup_epochs", 10)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=e2e_cfg["lr"],
        weight_decay=e2e_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda ep: warmup_cosine_lr(ep, warmup_epochs, total_epochs)
    )
    weights = e2e_cfg["loss_weights"]
    save_dir = os.path.join(cfg["checkpoint"]["save_dir"], "e2e")
    best_loss = float("inf")

    for epoch in range(total_epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"E2E Epoch {epoch + 1}"):
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            outputs = model(batch["rgb"], batch["points"])
            losses = compute_e2e_losses(outputs, batch, weights)
            loss = losses["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        avg_loss = epoch_loss / max(n_batches, 1)
        logger.log({"e2e/train_loss": avg_loss, "epoch": epoch + 1})

        # Validation
        val_metrics = validate_e2e(model, val_loader, cfg, device)
        logger.log(
            {
                "e2e/val_loss": val_metrics["loss"],
                "e2e/type_acc": val_metrics["type_acc"],
                "e2e/ori_err": val_metrics["ori_err"],
                "e2e/pos_err": val_metrics["pos_err"],
                "e2e/state_err": val_metrics["state_err"],
            }
        )

        if (epoch + 1) % cfg["training"]["save_interval"] == 0:
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, f"epoch_{epoch + 1}.pth"),
            )

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, "best.pth"),
            )

        print(
            f"E2E Epoch {epoch + 1}: "
            f"train_loss={avg_loss:.4f}, val_loss={val_metrics['loss']:.4f}, "
            f"type_acc={val_metrics['type_acc']:.4f}, "
            f"ori_err={val_metrics['ori_err']:.1f}\u00b0, "
            f"pos_err={val_metrics['pos_err']:.4f}, "
            f"state_err={val_metrics['state_err']:.4f}"
        )


def validate_e2e(model, val_loader, cfg, device):
    model.eval()
    weights = cfg["e2e"]["loss_weights"]
    total_loss = 0.0
    total_type_acc = 0.0
    total_ori_err = 0.0
    total_pos_err = 0.0
    total_state_err = 0.0
    n_batches = 0
    n_movable = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            outputs = model(batch["rgb"], batch["points"])
            losses = compute_e2e_losses(outputs, batch, weights)
            total_loss += losses["loss"].item()

            movable_mask = losses["movable_mask"]
            if movable_mask.any():
                total_type_acc += (
                    (outputs["joint_type"].argmax(dim=-1)[movable_mask] == batch["joint_type"][movable_mask])
                    .float()
                    .sum()
                    .item()
                )
                total_ori_err += orientation_error(
                    outputs["joint_params"]["u"], batch["joint_axis"]
                )[movable_mask].sum().item()
                total_pos_err += position_error(
                    outputs["joint_params"]["h"],
                    outputs["joint_params"]["u"],
                    batch["joint_origin"],
                    batch["joint_axis"],
                )[movable_mask].sum().item()
                total_state_err += state_error(
                    outputs["joint_params"]["v"], batch["joint_state"]
                )[movable_mask].sum().item()
                n_movable += int(movable_mask.sum().item())
            n_batches += 1

    n = max(n_batches, 1)
    metric_n = max(n_movable, 1)
    return {
        "loss": total_loss / n,
        "type_acc": total_type_acc / metric_n,
        "ori_err": total_ori_err / metric_n,
        "pos_err": total_pos_err / metric_n,
        "state_err": total_state_err / metric_n,
    }


# ---------------------------------------------------------------------------
# Staged training (updated with correct losses)
# ---------------------------------------------------------------------------


def train_stage1(model, train_loader, val_loader, cfg, logger, device):
    """Stage 1: Movability pre-training."""
    stage_cfg = cfg["stage1"]
    optimizer = torch.optim.Adam(
        get_trainable_params(model),
        lr=stage_cfg["lr"],
        weight_decay=stage_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=stage_cfg["epochs"]
    )
    save_dir = os.path.join(cfg["checkpoint"]["save_dir"], "stage1_movability")
    best_loss = float("inf")

    for epoch in range(stage_cfg["epochs"]):
        model.train()
        epoch_loss = 0.0
        epoch_samples = 0

        for batch in tqdm(train_loader, desc=f"Stage1 Epoch {epoch + 1}"):
            rgb = batch["rgb"].to(device)
            points = batch["points"].to(device)
            mov_gt = batch.get(
                "movability", torch.zeros(rgb.shape[0], points.shape[1])
            ).to(device)

            outputs = model(rgb, points)
            metrics = compute_stage1_movability_metrics(outputs, mov_gt)
            loss = metrics["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_samples = metrics["count"]
            epoch_loss += loss.item() * batch_samples
            epoch_samples += batch_samples

        scheduler.step()

        avg_loss = epoch_loss / max(epoch_samples, 1)
        logger.log({"stage1/train_loss": avg_loss, "epoch": epoch + 1})

        val_metrics = validate_stage1(model, val_loader, device)
        val_loss = val_metrics["loss"]
        logger.log(
            {
                "stage1/val_loss": val_loss,
                "stage1/val_acc": val_metrics["acc"],
                "stage1/val_ap": val_metrics["ap"],
            }
        )

        if (epoch + 1) % cfg["training"]["save_interval"] == 0:
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, f"epoch_{epoch + 1}.pth"),
            )

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, "best.pth"),
            )

        print(
            f"Stage1 Epoch {epoch + 1}: "
            f"train_loss={avg_loss:.4f}, val_loss={val_loss:.4f}, "
            f"val_acc={val_metrics['acc']:.4f}, val_ap={val_metrics['ap']:.4f}"
        )


def validate_stage1(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0
    all_preds = []
    all_gts = []
    with torch.no_grad():
        for batch in val_loader:
            rgb = batch["rgb"].to(device)
            points = batch["points"].to(device)
            mov_gt = batch.get(
                "movability", torch.zeros(rgb.shape[0], points.shape[1])
            ).to(device)

            outputs = model(rgb, points)
            metrics = compute_stage1_movability_metrics(outputs, mov_gt)
            batch_samples = metrics["count"]

            total_loss += metrics["loss"].item() * batch_samples
            total_correct += metrics["correct"].item()
            total_samples += batch_samples

            all_preds.append(metrics["logits"])
            all_gts.append(metrics["targets"])

    n = max(total_samples, 1)
    all_preds = torch.cat(all_preds, dim=0)
    all_gts = torch.cat(all_gts, dim=0)

    valid = ~torch.isnan(all_preds)
    if valid.any():
        ap = movability_ap(all_preds[valid], all_gts[valid])
    else:
        ap = 0.0

    return {"loss": total_loss / n, "acc": total_correct / n, "ap": ap}


def train_stage2(model, train_loader, val_loader, cfg, logger, device):
    """Stage 2: Joint parameter training (freeze movability decoder)."""
    stage_cfg = cfg["stage2"]
    freeze_module(model.mov_decoder)

    optimizer = torch.optim.Adam(
        get_trainable_params(model),
        lr=stage_cfg["lr"],
        weight_decay=stage_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=stage_cfg["epochs"]
    )
    save_dir = os.path.join(cfg["checkpoint"]["save_dir"], "stage2_joint_params")
    weights = stage_cfg["loss_weights"]
    best_loss = float("inf")

    for epoch in range(stage_cfg["epochs"]):
        model.train()
        epoch_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Stage2 Epoch {epoch + 1}"):
            rgb = batch["rgb"].to(device)
            points = batch["points"].to(device)
            type_gt = batch["joint_type"].to(device)
            axis_gt = batch["joint_axis"].to(device)
            origin_gt = batch["joint_origin"].to(device)
            state_gt = batch["joint_state"].to(device)

            outputs = model(rgb, points)

            loss_type = F.cross_entropy(outputs["joint_type"], type_gt)
            loss_ori = direction_loss(outputs["joint_params"]["u"], axis_gt)
            loss_pos = point_to_line_loss(
                outputs["joint_params"]["h"], origin_gt, axis_gt
            )
            loss_state = F.l1_loss(outputs["joint_params"]["v"], state_gt)

            loss = (
                weights["type"] * loss_type
                + weights["ori"] * loss_ori
                + weights["pos"] * loss_pos
                + weights["state"] * loss_state
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

        scheduler.step()

        avg_loss = epoch_loss / len(train_loader)
        logger.log({"stage2/train_loss": avg_loss, "epoch": epoch + 1})

        val_metrics = validate_stage2(model, val_loader, cfg, device)
        val_loss = val_metrics["loss"]
        logger.log(
            {
                "stage2/val_loss": val_loss,
                "stage2/type_acc": val_metrics["type_acc"],
                "stage2/ori_err": val_metrics["ori_err"],
                "stage2/pos_err": val_metrics["pos_err"],
                "stage2/state_err": val_metrics["state_err"],
            }
        )

        if (epoch + 1) % cfg["training"]["save_interval"] == 0:
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, f"epoch_{epoch + 1}.pth"),
            )

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, "best.pth"),
            )

        print(
            f"Stage2 Epoch {epoch + 1}: "
            f"train_loss={avg_loss:.4f}, val_loss={val_loss:.4f}, "
            f"type_acc={val_metrics['type_acc']:.4f}, "
            f"ori_err={val_metrics['ori_err']:.1f}\u00b0, "
            f"pos_err={val_metrics['pos_err']:.4f}, "
            f"state_err={val_metrics['state_err']:.4f}"
        )


def validate_stage2(model, val_loader, cfg, device):
    model.eval()
    total_loss = 0.0
    total_type_acc = 0.0
    total_ori_err = 0.0
    total_pos_err = 0.0
    total_state_err = 0.0
    weights = cfg["stage2"]["loss_weights"]
    with torch.no_grad():
        for batch in val_loader:
            rgb = batch["rgb"].to(device)
            points = batch["points"].to(device)
            type_gt = batch["joint_type"].to(device)
            axis_gt = batch["joint_axis"].to(device)
            origin_gt = batch["joint_origin"].to(device)
            state_gt = batch["joint_state"].to(device)

            outputs = model(rgb, points)

            loss_type = F.cross_entropy(outputs["joint_type"], type_gt)
            loss_ori = direction_loss(outputs["joint_params"]["u"], axis_gt)
            loss_pos = point_to_line_loss(
                outputs["joint_params"]["h"], origin_gt, axis_gt
            )
            loss_state = F.l1_loss(outputs["joint_params"]["v"], state_gt)

            loss = (
                weights["type"] * loss_type
                + weights["ori"] * loss_ori
                + weights["pos"] * loss_pos
                + weights["state"] * loss_state
            )
            total_loss += loss.item()

            total_type_acc += type_accuracy(outputs["joint_type"], type_gt)
            total_ori_err += (
                orientation_error(outputs["joint_params"]["u"], axis_gt).mean().item()
            )
            total_pos_err += (
                position_error(
                    outputs["joint_params"]["h"],
                    outputs["joint_params"]["u"],
                    origin_gt,
                    axis_gt,
                )
                .mean()
                .item()
            )
            total_state_err += (
                state_error(outputs["joint_params"]["v"], state_gt).mean().item()
            )

    n = max(len(val_loader), 1)
    return {
        "loss": total_loss / n,
        "type_acc": total_type_acc / n,
        "ori_err": total_ori_err / n,
        "pos_err": total_pos_err / n,
        "state_err": total_state_err / n,
    }


def train_stage3(model, train_loader, val_loader, cfg, logger, device):
    """Stage 3: Perception score training (freeze all except score decoder)."""
    del val_loader

    for param in model.parameters():
        param.requires_grad = False
    for param in model.score_decoder.parameters():
        param.requires_grad = True

    stage_cfg = cfg["stage3"]
    optimizer = torch.optim.Adam(
        get_trainable_params(model),
        lr=stage_cfg["lr"],
        weight_decay=stage_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=stage_cfg["epochs"]
    )
    save_dir = os.path.join(cfg["checkpoint"]["save_dir"], "stage3_perception_score")
    best_loss = float("inf")

    for epoch in range(stage_cfg["epochs"]):
        model.train()
        model.resnet.eval()
        model.pointnet2.eval()
        model.mldm.eval()
        model.fusion.eval()
        model.mov_decoder.eval()
        model.voting.eval()
        model.type_decoder.eval()

        epoch_loss = 0.0
        epoch_mae = 0.0

        for batch in tqdm(train_loader, desc=f"Stage3 Epoch {epoch + 1}"):
            rgb = batch["rgb"].to(device)
            points = batch["points"].to(device)
            axis_gt = batch["joint_axis"].to(device)
            origin_gt = batch["joint_origin"].to(device)

            outputs = model(rgb, points)

            with torch.no_grad():
                ori_err = orientation_error(outputs["joint_params"]["u"], axis_gt)
                pos_err = position_error(
                    outputs["joint_params"]["h"],
                    outputs["joint_params"]["u"],
                    origin_gt,
                    axis_gt,
                )
                score_gt = torch.exp(-(ori_err / 45.0 + pos_err / 0.1)).unsqueeze(-1)

            loss = F.mse_loss(outputs["perception_score"], score_gt)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_mae += F.l1_loss(
                outputs["perception_score"], score_gt
            ).item()

        scheduler.step()

        avg_loss = epoch_loss / len(train_loader)
        avg_mae = epoch_mae / len(train_loader)
        logger.log(
            {
                "stage3/train_loss": avg_loss,
                "stage3/train_mae": avg_mae,
                "epoch": epoch + 1,
            }
        )

        if (epoch + 1) % cfg["training"]["save_interval"] == 0:
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, f"epoch_{epoch + 1}.pth"),
            )

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                os.path.join(save_dir, "best.pth"),
            )

        print(
            f"Stage3 Epoch {epoch + 1}: "
            f"train_loss={avg_loss:.4f}, train_mae={avg_mae:.4f}"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Train MARS MFFP model")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--stage",
        type=int,
        required=True,
        choices=[0, 1, 2, 3],
        help="0=end-to-end, 1=movability, 2=joint params, 3=perception score",
    )
    parser.add_argument("--stage1_ckpt", type=str, default=None)
    parser.add_argument("--stage2_ckpt", type=str, default=None)
    parser.add_argument(
        "--categories",
        type=str,
        nargs="+",
        default=None,
        help="Train on specific categories only, e.g. --categories Laptop Door",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)

    cfg["stage"] = args.stage
    if args.stage1_ckpt:
        cfg["stage1_ckpt"] = args.stage1_ckpt
    if args.stage2_ckpt:
        cfg["stage2_ckpt"] = args.stage2_ckpt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_categories = (
        cfg["data"]["categories"]["revolute"]
        + cfg["data"]["categories"]["prismatic"]
    )
    if args.categories:
        invalid = set(args.categories) - set(all_categories)
        if invalid:
            parser.error(f"Unknown categories: {invalid}. Valid: {all_categories}")
        all_categories = args.categories
        print(f"Training on selected categories: {all_categories}")

    # Determine batch size and data config
    if args.stage == 0:
        batch_size = cfg["e2e"]["batch_size"]
    else:
        stage_key = f"stage{args.stage}"
        batch_size = cfg[stage_key]["batch_size"]

    view_split_config = cfg["data"].get("view_split", {})
    data_root = resolve_data_root(cfg, args.stage)
    print(f"Using data root: {data_root}")

    train_dataset = SAPIENDataset(
        data_root=data_root,
        split="train",
        mode="single_view",
        categories=all_categories,
        num_points=cfg["data"]["num_points"],
        image_size=cfg["data"]["image_size"],
        view_split_config=view_split_config,
    )
    val_dataset = SAPIENDataset(
        data_root=data_root,
        split="val",
        mode="single_view",
        categories=all_categories,
        num_points=cfg["data"]["num_points"],
        image_size=cfg["data"]["image_size"],
        view_split_config=view_split_config,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"]["pin_memory"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"]["pin_memory"],
    )

    model = MFFP(cfg["model"]).to(device)

    if args.stage >= 2:
        ckpt_path = cfg.get("stage1_ckpt") or os.path.join(
            cfg["checkpoint"]["save_dir"], "stage1_movability", "best.pth"
        )
        print(f"Loading stage1 checkpoint from {ckpt_path}")
        load_checkpoint(model, ckpt_path)

    if args.stage >= 3:
        ckpt_path = cfg.get("stage2_ckpt") or os.path.join(
            cfg["checkpoint"]["save_dir"], "stage2_joint_params", "best.pth"
        )
        print(f"Loading stage2 checkpoint from {ckpt_path}")
        load_checkpoint(model, ckpt_path)

    logger = Logger(cfg, run_name=f"mars_stage{args.stage}")

    if args.stage == 0:
        train_e2e(model, train_loader, val_loader, cfg, logger, device)
    elif args.stage == 1:
        train_stage1(model, train_loader, val_loader, cfg, logger, device)
    elif args.stage == 2:
        train_stage2(model, train_loader, val_loader, cfg, logger, device)
    elif args.stage == 3:
        train_stage3(model, train_loader, val_loader, cfg, logger, device)

    logger.finish()
    print(f"Stage {args.stage} training complete.")


if __name__ == "__main__":
    main()
