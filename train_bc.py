import gymnasium as gym
import flappy_bird_env  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from gymnasium.wrappers import GrayScaleObservation, ResizeObservation


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FlappyDataset(Dataset):
    def __init__(self, observations, actions):
        """
        observations: (N, H, W, C)
        actions: (N,)
        """
        self.obs = observations
        self.actions = actions

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        obs = self.obs[idx]  # (H, W, C)
        # on permute en (C, H, W) pour PyTorch
        obs = np.transpose(obs, (2, 0, 1)).astype(np.float32) / 255.0
        action = self.actions[idx].astype(np.int64)
        return torch.tensor(obs), torch.tensor(action)


class BCFlappyNet(nn.Module):
    def __init__(self, in_channels: int, n_actions: int = 2):
        super().__init__()
        # CNN type Atari / DQN
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        # taille après conv : on la calcule avec un forward fictif
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 84, 84)
            n_flatten = self.conv(dummy).view(1, -1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def make_bc_env():
    """
    Env utilisé seulement pour connaître la forme des observations
    ou pour tester ensuite.
    """
    env = gym.make("FlappyBird-v0", render_mode=None)
    env = GrayScaleObservation(env, keep_dim=True)
    env = ResizeObservation(env, (84, 84))
    return env


def main():
    # ---------- Charger dataset ----------
    try:
        data = np.load("demos_flappy.npz")
    except FileNotFoundError:
        print("❌ Fichier demos_flappy.npz introuvable. Lance d'abord record_demos.py")
        return

    observations = data["observations"]  # (N, H, W, C)
    actions = data["actions"]            # (N,)

    print(f"Dataset chargé : {observations.shape[0]} étapes")

    # ---------- Poids de classe ----------
    n0 = (actions == 0).sum()
    n1 = (actions == 1).sum()
    print(f"Stats actions: 0 -> {n0}, 1 -> {n1}")

    w0 = 1.0
    w1 = n0 / max(1, n1)  # ≈ 2.7 chez toi
    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=DEVICE)
    print(f"Poids de classes utilisés: {class_weights}")

    # ---------- Dataset / DataLoader ----------
    dataset = FlappyDataset(observations, actions)

    n = len(dataset)
    n_train = int(0.9 * n)
    n_val = n - n_train
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False)

    # ---------- Modèle ----------
    _, H, W, C = observations.shape
    model = BCFlappyNet(in_channels=C).to(DEVICE)
    print(f"Modèle BCFlappyNet avec {C} canaux d'entrée")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # ---------- Entraînement ----------
    n_epochs = 20  # un peu plus long

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for obs_batch, act_batch in train_loader:
            obs_batch = obs_batch.to(DEVICE)
            act_batch = act_batch.to(DEVICE)

            optimizer.zero_grad()
            logits = model(obs_batch)
            loss = criterion(logits, act_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * obs_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == act_batch).sum().item()
            total += obs_batch.size(0)

        train_loss /= total
        train_acc = correct / total

        # ----- Validation -----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for obs_batch, act_batch in val_loader:
                obs_batch = obs_batch.to(DEVICE)
                act_batch = act_batch.to(DEVICE)
                logits = model(obs_batch)
                loss = criterion(logits, act_batch)
                val_loss += loss.item() * obs_batch.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == act_batch).sum().item()
                val_total += obs_batch.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        print(
            f"Epoch {epoch}/{n_epochs} | "
            f"Train loss: {train_loss:.4f}, acc: {train_acc:.3f} | "
            f"Val loss: {val_loss:.4f}, acc: {val_acc:.3f}"
        )

    # ---------- Sauvegarde ----------
    torch.save(model.state_dict(), "bc_flappy.pt")
    print("✅ Modèle BC sauvegardé dans bc_flappy.pt")


if __name__ == "__main__":
    main()
