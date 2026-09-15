"""Behavior-cloning training on the collected pick-and-place demonstrations
(demos/pickplace_ainex/*.pt, from pickplace_decoupled_rollout.py --collect_demos).

This is the natural completion of the pipeline the research identified: real systems
convert scripted/hybrid demonstration success into a proper learned policy via imitation
learning, rather than shipping the scripted controller directly (matching the local
lerobot_mujoco_sim reference repo's own scripted-FSM -> data collection -> ACT workflow).
A trained policy here could eventually replace the IK solver + scripted attach at
inference time with a single, deployable neural network -- though this first pass is
pure supervised behavior cloning (no DAgger/distillation refinements yet).

No Isaac Sim needed -- this is pure PyTorch on saved tensors.
"""
import argparse
import glob
import os

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

parser = argparse.ArgumentParser()
parser.add_argument("--demo_dir", type=str, default="demos/pickplace_ainex")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch_size", type=int, default=256)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--out", type=str, default="demos/pickplace_bc_policy.pt")
parser.add_argument("--arm_only", action="store_true",
                     help="Train BC only on the arm+gripper action dims (indices [2,7,11,15,19] in "
                          "AiNex's 24-joint action ordering) instead of all 24 -- the legs are already "
                          "a solved, working frozen policy, so asking the network to also relearn "
                          "balance/locomotion just adds unnecessary distribution-shift risk. This "
                          "mirrors the hybrid architecture's own division of labor (frozen legs + "
                          "learned/IK-driven arm) rather than distilling the whole body end-to-end.")
args = parser.parse_args()

ARM_GRIPPER_IDX = [2, 7, 11, 15, 19]

device = "cuda" if torch.cuda.is_available() else "cpu"


class DemoDataset(Dataset):
    """Flattens all (obs, action) pairs across all demo trajectories into one dataset --
    plain behavior cloning treats each timestep as an i.i.d. supervised example."""

    def __init__(self, demo_dir):
        self.obs, self.actions = [], []
        files = sorted(glob.glob(os.path.join(demo_dir, "demo_*.pt")))
        assert files, f"No demo files found in {demo_dir}"
        for f in files:
            d = torch.load(f, weights_only=False)
            self.obs.append(d["obs"])
            self.actions.append(d["actions"])
        self.obs = torch.cat(self.obs, dim=0)
        self.actions = torch.cat(self.actions, dim=0)
        if args.arm_only:
            self.actions = self.actions[:, ARM_GRIPPER_IDX]
        print(f"[BC] Loaded {len(files)} demos, {self.obs.shape[0]} total (obs, action) pairs", flush=True)
        print(f"[BC] obs dim: {self.obs.shape[1]}  action dim: {self.actions.shape[1]}", flush=True)

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, idx):
        return self.obs[idx], self.actions[idx]


class BCPolicy(nn.Module):
    """Same architecture as the RL policy's actor MLP (84->128->128->128->24, ELU) so the
    resulting network is a drop-in comparable-capacity replacement."""

    def __init__(self, obs_dim=84, action_dim=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)


def main():
    dataset = DemoDataset(args.demo_dir)
    n_val = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    obs_dim = dataset.obs.shape[1]
    action_dim = dataset.actions.shape[1]
    policy = BCPolicy(obs_dim, action_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    print(f"[BC] Training on {device}: {n_train} train / {n_val} val examples, "
          f"{args.epochs} epochs", flush=True)

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        policy.train()
        train_loss = 0.0
        for obs_batch, action_batch in train_loader:
            obs_batch, action_batch = obs_batch.to(device), action_batch.to(device)
            pred = policy(obs_batch)
            loss = loss_fn(pred, action_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * obs_batch.shape[0]
        train_loss /= n_train

        policy.eval()
        val_loss = 0.0
        with torch.no_grad():
            for obs_batch, action_batch in val_loader:
                obs_batch, action_batch = obs_batch.to(device), action_batch.to(device)
                pred = policy(obs_batch)
                val_loss += loss_fn(pred, action_batch).item() * obs_batch.shape[0]
        val_loss /= n_val

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state_dict": policy.state_dict(), "obs_dim": obs_dim,
                        "action_dim": action_dim, "epoch": epoch, "val_loss": val_loss,
                        "arm_only": args.arm_only, "arm_gripper_idx": ARM_GRIPPER_IDX}, args.out)

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"[BC] epoch {epoch:4d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}"
                  f"  (best={best_val_loss:.6f})", flush=True)

    print(f"\n[BC] Training complete. Best val_loss={best_val_loss:.6f}, saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
