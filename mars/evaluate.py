import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mars.datasets.sapien_dataset import SAPIENDataset
from mars.models.dqn import DQNAgent
from mars.models.mffp import MFFP
from mars.utils.config import load_config
from mars.utils.metrics import (
    MetricsAccumulator,
    orientation_error,
    position_error,
    state_error,
    type_accuracy,
)


def evaluate_single_view(model, test_loader, device):
    """Evaluate MFFP with single viewpoint (Table 1 & 2)."""
    model.eval()
    accumulator = MetricsAccumulator()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Single-view eval"):
            rgb = batch["rgb"].to(device)
            points = batch["points"].to(device)
            type_gt = batch["joint_type"].to(device)
            axis_gt = batch["joint_axis"].to(device)
            origin_gt = batch["joint_origin"].to(device)
            state_gt = batch["joint_state"].to(device)

            outputs = model(rgb, points)

            ori_err = orientation_error(outputs["joint_params"]["u"], axis_gt)
            pos_err = position_error(
                outputs["joint_params"]["h"],
                outputs["joint_params"]["u"],
                origin_gt,
                axis_gt,
            )
            st_err = state_error(outputs["joint_params"]["v"], state_gt)
            _ = type_accuracy(outputs["joint_type"], type_gt)

            for i in range(rgb.shape[0]):
                accumulator.update(
                    category=batch["category"][i],
                    type_acc=float(
                        (outputs["joint_type"][i].argmax() == type_gt[i]).item()
                    ),
                    ori_err=ori_err[i].item(),
                    pos_err=pos_err[i].item(),
                    state_err=st_err[i].item(),
                )

    return accumulator


def evaluate_active_sensing(mffp, dqn_agent, test_loader, env, cfg, device):
    """Evaluate with DQN active sensing (Table 3)."""
    del env
    mffp.eval()
    accumulator = MetricsAccumulator()
    num_steps = cfg["eval"].get("active_sensing_steps", 5)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Active sensing eval"):
            for i in range(batch["rgb_views"].shape[0]):
                rgb_views = batch["rgb_views"][i]
                points_views = batch["points_views"][i]
                type_gt = batch["joint_type"][i]
                axis_gt = batch["joint_axis"][i].to(device)
                origin_gt = batch["joint_origin"][i].to(device)
                state_gt = batch["joint_state"][i].to(device)

                import random

                camera_idx = random.randint(0, 15)

                rgb_t = rgb_views[camera_idx].unsqueeze(0).to(device)
                points_t = points_views[camera_idx].unsqueeze(0).to(device)

                outputs = mffp(rgb_t, points_t)
                cls_feat = outputs["cls_feature"].squeeze(0)

                for _ in range(num_steps):
                    state = dqn_agent.make_state(cls_feat, camera_idx).to(device)
                    action = dqn_agent.select_action(state, greedy=True)

                    rgb_t = rgb_views[action].unsqueeze(0).to(device)
                    points_t = points_views[action].unsqueeze(0).to(device)

                    outputs = mffp(rgb_t, points_t)
                    cls_feat = outputs["cls_feature"].squeeze(0)
                    camera_idx = action

                ori_err = orientation_error(outputs["joint_params"]["u"], axis_gt.unsqueeze(0))
                pos_err = position_error(
                    outputs["joint_params"]["h"],
                    outputs["joint_params"]["u"],
                    origin_gt.unsqueeze(0),
                    axis_gt.unsqueeze(0),
                )
                st_err = state_error(outputs["joint_params"]["v"], state_gt.unsqueeze(0))

                accumulator.update(
                    category=batch["category"][i],
                    type_acc=float((outputs["joint_type"].argmax(-1) == type_gt).item()),
                    ori_err=ori_err[0].item(),
                    pos_err=pos_err[0].item(),
                    state_err=st_err[0].item(),
                )

    return accumulator


def main():
    parser = argparse.ArgumentParser(description="Evaluate MARS model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/eval.yaml",
    )
    parser.add_argument(
        "--eval_mode",
        type=str,
        default="single_view",
        choices=["single_view", "active_sensing"],
    )
    parser.add_argument("--mffp_ckpt", type=str, required=True)
    parser.add_argument("--dqn_ckpt", type=str, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mffp = MFFP(cfg["model"]).to(device)
    ckpt = torch.load(args.mffp_ckpt, map_location=device)
    mffp.load_state_dict(ckpt["model"])

    all_categories = cfg["data"]["categories"]["revolute"] + cfg["data"]["categories"]["prismatic"]
    view_split_config = cfg["data"].get("view_split", {})

    if args.eval_mode == "single_view":
        test_dataset = SAPIENDataset(
            data_root=cfg["data"]["root"],
            split=cfg["data"].get("split", "test"),
            mode="single_view",
            categories=all_categories,
            num_points=cfg["data"]["num_points"],
            image_size=cfg["data"]["image_size"],
            view_split_config=view_split_config,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg["eval"]["batch_size"],
            shuffle=False,
            num_workers=cfg["training"]["num_workers"],
        )
        accumulator = evaluate_single_view(mffp, test_loader, device)

    elif args.eval_mode == "active_sensing":
        if args.dqn_ckpt is None:
            raise ValueError("--dqn_ckpt required for active_sensing mode")

        dqn_cfg = cfg["dqn"]
        dqn_cfg["state_dim"] = cfg["model"]["d_model"] + cfg["env"]["num_viewpoints"]
        dqn_cfg["num_actions"] = cfg["env"]["num_viewpoints"]
        agent = DQNAgent(dqn_cfg)
        agent.load(args.dqn_ckpt)
        agent.q_network.to(device)
        agent.q_network.eval()

        test_dataset = SAPIENDataset(
            data_root=cfg["data"]["root"],
            split=cfg["data"].get("split", "test"),
            mode="multi_view",
            categories=all_categories,
            num_points=cfg["data"]["num_points"],
            image_size=cfg["data"]["image_size"],
            view_split_config=view_split_config,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=cfg["training"]["num_workers"],
        )
        accumulator = evaluate_active_sensing(mffp, agent, test_loader, None, cfg, device)

    summary = accumulator.summarize()
    accumulator.print_table(summary)

    output_dir = cfg.get("output_dir", "results")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{args.eval_mode}_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
