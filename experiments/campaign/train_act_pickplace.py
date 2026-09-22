"""Action Chunking training on the collected pick-and-place demonstrations."""
import argparse
import glob
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

ARM_GRIPPER_IDX = [2, 7, 11, 15, 19]

class ACTDemoDataset(Dataset):
    def __init__(self, demo_dir, history_len, chunk_size, arm_only=False):
        self.obs_history = []
        self.action_chunks = []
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
                # History (pad with first obs if needed)
                start_t = max(0, t - history_len + 1)
                hist = obs[start_t:t+1]
                if hist.shape[0] < history_len:
                    pad = obs[0].unsqueeze(0).repeat(history_len - hist.shape[0], 1)
                    hist = torch.cat([pad, hist], dim=0)
                
                # Chunk (pad with last action if needed)
                end_t = min(T, t + chunk_size)
                chunk = acts[t:end_t]
                if chunk.shape[0] < chunk_size:
                    pad = acts[-1].unsqueeze(0).repeat(chunk_size - chunk.shape[0], 1)
                    chunk = torch.cat([chunk, pad], dim=0)
                    
                self.obs_history.append(hist.flatten())
                self.action_chunks.append(chunk.flatten())
                
        self.obs_history = torch.stack(self.obs_history, dim=0)
        self.action_chunks = torch.stack(self.action_chunks, dim=0)
        print(f"[ACT] Loaded {len(files)} demos, {self.obs_history.shape[0]} total pairs", flush=True)

    def __len__(self):
        return self.obs_history.shape[0]

    def __getitem__(self, idx):
        return self.obs_history[idx], self.action_chunks[idx]

class ACTPolicy(nn.Module):
    def __init__(self, obs_dim=84, history_len=10, chunk_size=15, action_dim=24, hidden_dims=None):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        # Default matches the original, fixed architecture exactly (backward-compatible
        # with every checkpoint trained before hidden_dims existed as a parameter).
        if hidden_dims is None:
            hidden_dims = [512, 512, 256]
        layers = []
        in_dim = obs_dim * history_len
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ELU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, chunk_size * action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        out = self.net(x)
        return out.view(-1, self.chunk_size, self.action_dim)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo_dir", type=str, default="/home/milav/code/rl-sim/experiments/campaign/demos/pickplace_ainex")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--history_len", type=int, default=10)
    parser.add_argument("--chunk_size", type=int, default=15)
    parser.add_argument("--out", type=str, default="/home/milav/code/rl-sim/experiments/campaign/demos/pickplace_act_policy.pt")
    parser.add_argument("--arm_only", action="store_true")
    parser.add_argument("--hidden_dims", type=str, default="512,512,256",
                         help="Comma-separated MLP hidden layer sizes. Default matches the "
                              "original fixed architecture exactly.")
    args = parser.parse_args()
    hidden_dims = [int(x) for x in args.hidden_dims.split(",")]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = ACTDemoDataset(args.demo_dir, args.history_len, args.chunk_size, args.arm_only)
    n_val = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    obs_dim = dataset.obs_history.shape[1] // args.history_len
    action_dim = dataset.action_chunks.shape[1] // args.chunk_size
    policy = ACTPolicy(obs_dim, args.history_len, args.chunk_size, action_dim, hidden_dims=hidden_dims).to(device)
    print(f"[ACT] hidden_dims={hidden_dims}", flush=True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss() # L1 loss is often better for ACT

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        policy.train()
        train_loss = 0.0
        for obs_batch, action_batch in train_loader:
            obs_batch, action_batch = obs_batch.to(device), action_batch.to(device)
            # action_batch is flat, reshape to compute loss cleanly, though L1 works flat too
            action_batch = action_batch.view(-1, args.chunk_size, action_dim)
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
                action_batch = action_batch.view(-1, args.chunk_size, action_dim)
                pred = policy(obs_batch)
                val_loss += loss_fn(pred, action_batch).item() * obs_batch.shape[0]
        val_loss /= n_val

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state_dict": policy.state_dict(), "obs_dim": obs_dim,
                        "action_dim": action_dim, "history_len": args.history_len, 
                        "chunk_size": args.chunk_size, "epoch": epoch, "val_loss": val_loss,
                        "arm_only": args.arm_only, "arm_gripper_idx": ARM_GRIPPER_IDX,
                        "hidden_dims": hidden_dims}, args.out)

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"[ACT] epoch {epoch:4d}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}"
                  f"  (best={best_val_loss:.6f})", flush=True)

    print(f"\n[ACT] Training complete. Best val_loss={best_val_loss:.6f}, saved to {args.out}", flush=True)

if __name__ == "__main__":
    main()
