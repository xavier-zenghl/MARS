import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from mars.envs.sapien_env import ArticulationEnv
from mars.models.dqn import DQNAgent
from mars.models.mffp import MFFP
from mars.utils.config import load_config
from mars.utils.logger import Logger


def compute_reward(prev_score, curr_score, prev_points, curr_points, lam=0.1):
    """Compute reward: score gain + point cloud variation."""
    delta_score = curr_score - prev_score

    if prev_points is not None:
        n = min(len(curr_points), len(prev_points))
        pc_diff = np.mean(np.linalg.norm(curr_points[:n] - prev_points[:n], axis=-1))
    else:
        pc_diff = 0.0

    return delta_score + lam * pc_diff


def _obs_to_tensors(obs, device, image_size=224):
    """Convert observation dict to model input tensors."""
    from PIL import Image
    from torchvision import transforms as T

    transform = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    rgb = Image.fromarray(obs["rgb"])
    rgb_t = transform(rgb).unsqueeze(0).to(device)
    points_t = torch.from_numpy(obs["points"]).unsqueeze(0).to(device)
    return rgb_t, points_t


def _sample_urdf(urdf_dir, categories):
    """Sample a random URDF path from dataset root."""
    del categories
    urdfs = list(Path(urdf_dir).rglob("mobility.urdf"))
    if not urdfs:
        raise FileNotFoundError(f"No URDF files found in {urdf_dir}")
    return str(random.choice(urdfs))


def train_dqn(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mffp = MFFP(cfg["model"]).to(device)
    mffp_ckpt = cfg.get("mffp_ckpt")
    if mffp_ckpt is None:
        mffp_ckpt = os.path.join(
            cfg["checkpoint"]["save_dir"], "stage3_perception_score", "best.pth"
        )
    ckpt = torch.load(mffp_ckpt, map_location=device)
    mffp.load_state_dict(ckpt["model"])
    mffp.eval()
    for param in mffp.parameters():
        param.requires_grad = False

    dqn_cfg = cfg["dqn"]
    dqn_cfg["state_dim"] = cfg["model"]["d_model"] + cfg["env"]["num_viewpoints"]
    dqn_cfg["num_actions"] = cfg["env"]["num_viewpoints"]
    agent = DQNAgent(dqn_cfg)
    agent.q_network.to(device)
    agent.target_network.to(device)

    env = ArticulationEnv(cfg["env"])

    logger = Logger(cfg, run_name="mars_dqn")
    save_dir = cfg.get(
        "output_dir", os.path.join(cfg["checkpoint"]["save_dir"], "stage4_dqn")
    )
    os.makedirs(save_dir, exist_ok=True)

    all_categories = cfg["data"]["categories"]["revolute"] + cfg["data"]["categories"]["prismatic"]
    urdf_dir = cfg["data"].get("urdf_dir", "data/partnet_mobility")

    total_steps = dqn_cfg["total_steps"]
    max_ep_steps = dqn_cfg.get("max_episode_steps", 5)
    lam = dqn_cfg.get("reward_lambda", 0.1)

    best_reward = float("-inf")
    episode_rewards = []

    for step in tqdm(range(total_steps), desc="DQN Training"):
        urdf_path = _sample_urdf(urdf_dir, all_categories)
        joint_state = random.uniform(0.0, 1.0)

        try:
            obs = env.reset(urdf_path, joint_state=joint_state)
        except Exception:
            continue

        camera_idx = random.randint(0, cfg["env"]["num_viewpoints"] - 1)
        obs = env.set_camera(camera_idx)

        rgb_t, points_t = _obs_to_tensors(obs, device, cfg["data"]["image_size"])
        with torch.no_grad():
            outputs = mffp(rgb_t, points_t)
            cls_feat = outputs["cls_feature"].squeeze(0)
            prev_score = outputs["perception_score"].item()

        prev_points = obs["points"]
        episode_reward = 0.0

        for ep_step in range(max_ep_steps):
            state = agent.make_state(cls_feat, camera_idx).to(device)
            action = agent.select_action(state)

            obs = env.set_camera(action)
            rgb_t, points_t = _obs_to_tensors(obs, device, cfg["data"]["image_size"])

            with torch.no_grad():
                outputs = mffp(rgb_t, points_t)
                new_cls_feat = outputs["cls_feature"].squeeze(0)
                curr_score = outputs["perception_score"].item()

            reward = compute_reward(prev_score, curr_score, prev_points, obs["points"], lam)
            done = ep_step == max_ep_steps - 1

            new_state = agent.make_state(new_cls_feat, action)

            agent.replay_buffer.push(
                state=state.cpu(),
                action=action,
                reward=reward,
                next_state=new_state.cpu(),
                done=done,
            )

            loss = agent.update()
            if loss is not None:
                logger.log({"dqn/loss": loss, "dqn/epsilon": agent.epsilon})

            cls_feat = new_cls_feat
            camera_idx = action
            prev_score = curr_score
            prev_points = obs["points"]
            episode_reward += reward

        episode_rewards.append(episode_reward)

        if step % 100 == 0 and episode_rewards:
            avg_reward = float(np.mean(episode_rewards[-100:]))
            logger.log({"dqn/avg_reward": avg_reward, "step": step})

            if avg_reward > best_reward:
                best_reward = avg_reward
                agent.save(os.path.join(save_dir, "best.pth"))

        if step % 1000 == 0:
            agent.save(os.path.join(save_dir, f"step_{step}.pth"))

    agent.save(os.path.join(save_dir, "final.pth"))
    env.close()
    logger.finish()
    print("DQN training complete.")


def main():
    parser = argparse.ArgumentParser(description="Train MARS DQN active sensing")
    parser.add_argument("--config", type=str, default="configs/train_dqn.yaml")
    parser.add_argument("--mffp_ckpt", type=str, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    if args.mffp_ckpt:
        cfg["mffp_ckpt"] = args.mffp_ckpt

    train_dqn(cfg)


if __name__ == "__main__":
    main()
