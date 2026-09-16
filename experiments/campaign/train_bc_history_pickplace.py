"""Behavior-cloning with temporal history on the collected pick-and-place demonstrations.
"""
import argparse
import glob
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

ARM_GRIPPER_IDX = [2, 7, 11, 15, 19]

class HistoryDemoDataset(Dataset):
    def __init__(self, demo_dir, history_len, arm_only=False):
        self.obs_history = []
        self.actions = []
        files = sorted(glob.glob(os.path.join(demo_dir, "demo_*.pt")))
        assert files, f"No demo files found in {demo_dir}"
        
        for f in files:
            d = torch.load(f, weights_only=False)
            obs = d["obs"]
            acts = d["actions"]
            if arm_only:
                acts = acts[:, ARM_GRIPPER_IDX]
                
            T = obs.shape[0]
            for t in range(T):
                start_t = max(0, t - history_len + 1)
                hist = obs[start_t:t+1]
                if hist.shape[0] < history_len:
                    pad = obs[0].unsqueeze(0).repeat(history_len - hist.shape[0], 1)
                    hist = torch.cat([pad, hist], dim=0)
                self.obs_history.append(hist.flatten())
                self.actions.append(acts[t])
                
        self.obs_history = torch.stack(self.obs_history, dim=0)
        self.actions = torch.stack(self.actions, dim=0)

    def __len__(self):
        return self.obs_history.shape[0]

    def __getitem__(self, idx):
        return self.obs_history[idx], self.actions[idx]

class BCHistoryPolicy(nn.Module):
    def __init__(self, obs_dim=84, history_len=10, action_dim=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim * history_len, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo_dir", type=str, default="demos/pickplace_ainex")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--history_len", type=int, default=10)
    parser.add_argument("--out", type=str, default="demos/pickplace_bc_history_policy.pt")
    parser.add_argument("--arm_only", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = HistoryDemoDataset(args.demo_dir, args.history_len, args.arm_only)
    n_val = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    obs_dim = dataset.obs_history.shape[1] // args.history_len
    action_dim = dataset.actions.shape[1]
    policy = BCHistoryPolicy(obs_dim, args.history_len, action_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        policy.train()
        for obs_batch, action_batch in train_loader:
            obs_batch, action_batch = obs_batch.to(device), action_batch.to(device)
            pred = policy(obs_batch)
            loss = loss_fn(pred, action_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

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
                        "action_dim": action_dim, "history_len": args.history_len, "epoch": epoch, "val_loss": val_loss,
                        "arm_only": args.arm_only, "arm_gripper_idx": ARM_GRIPPER_IDX}, args.out)

if __name__ == "__main__":
    main()
