import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import cv2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


class FlappyStackDataset(Dataset):
    def __init__(self, observations, actions, target_size=(84, 84)):
        """
        observations: (N, 4, H, W)
        actions:      (N,) avec 0 ou 1
        """
        self.actions = actions.astype(np.int64)

        N, C, H, W = observations.shape
        H_t, W_t = target_size

        # Resize en (84,84) pour être plus léger
        obs_resized = np.zeros((N, C, H_t, W_t), dtype=np.uint8)
        for i in range(N):
            for c in range(C):
                obs_resized[i, c] = cv2.resize(
                    observations[i, c], (W_t, H_t), interpolation=cv2.INTER_AREA
                )

        # (N, 4, 84, 84)
        self.observations = obs_resized

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        obs = self.observations[idx].astype(np.float32) / 255.0  # (4,84,84)
        act = self.actions[idx]
        return torch.from_numpy(obs), torch.tensor(act, dtype=torch.long)


class BCFlappyNetStack(nn.Module):
    def __init__(self, in_channels=4, n_actions=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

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


def load_one_dataset(path_npz):
    print(f"\n📂 Chargement dataset : {path_npz}")
    data = np.load(path_npz, allow_pickle=True)
    observations = data["observations"]
    actions = data["actions"]
    print("  Shape brute obs :", observations.shape)
    print("  Shape actions   :", actions.shape)

    if observations.ndim != 4:
        raise ValueError(f"{path_npz}: observations doit être 4D, obtenu {observations.ndim}D")

    # Cas (N,4,H,W) ou (N,H,W,4)
    if observations.shape[1] == 4:
        print("  Format détecté : (N,4,H,W) ✅")
    elif observations.shape[-1] == 4:
        print("  Format détecté : (N,H,W,4) -> transposition en (N,4,H,W) ✅")
        observations = np.transpose(observations, (0, 3, 1, 2))
    else:
        raise ValueError(f"{path_npz}: impossible de deviner les canaux, shape={observations.shape}")

    return observations, actions


def main():
    # === 1) Charger tous les datasets disponibles (BC + DAgger) ===
    obs_list = []
    act_list = []

    if os.path.exists("demos_flappy_stack.npz"):
        obs_bc, act_bc = load_one_dataset("demos_flappy_stack.npz")
        obs_list.append(obs_bc)
        act_list.append(act_bc)
    else:
        print("⚠️ demos_flappy_stack.npz non trouvé (BC de base).")

    if os.path.exists("demos_flappy_stack_dagger.npz"):
        obs_dag, act_dag = load_one_dataset("demos_flappy_stack_dagger.npz")
        obs_list.append(obs_dag)
        act_list.append(act_dag)
    else:
        print("⚠️ demos_flappy_stack_dagger.npz non trouvé (Dagger).")

    if len(obs_list) == 0:
        print("❌ Aucun dataset trouvé, rien à entraîner.")
        return

    observations = np.concatenate(obs_list, axis=0)
    actions = np.concatenate(act_list, axis=0)

    print("\n✅ Dataset fusionné :")
    print("  observations :", observations.shape)
    print("  actions      :", actions.shape)

    n0 = np.sum(actions == 0)
    n1 = np.sum(actions == 1)
    print(f"Stats actions (avant oversampling): 0 -> {n0}, 1 -> {n1}")

    # === 2) Oversampling des actions=1 pour équilibrer ===
    idx0 = np.where(actions == 0)[0]
    idx1 = np.where(actions == 1)[0]

    if len(idx1) == 0:
        raise ValueError("Il n'y a aucune action=1 dans le dataset, impossible d'entraîner une policy.")

    idx1_oversampled = np.random.choice(idx1, size=len(idx0), replace=True)
    new_indices = np.concatenate([idx0, idx1_oversampled])
    np.random.shuffle(new_indices)

    observations = observations[new_indices]
    actions = actions[new_indices]

    n0_new = np.sum(actions == 0)
    n1_new = np.sum(actions == 1)
    print(f"Stats actions (après oversampling): 0 -> {n0_new}, 1 -> {n1_new}")

    # Poids de classes équilibrés
    class_weights = torch.tensor([1.0, 1.0], dtype=torch.float32, device=DEVICE)
    print(f"Poids de classes utilisés: {class_weights}")

    # === 3) Dataset / DataLoaders ===
    full_dataset = FlappyStackDataset(observations, actions, target_size=(84, 84))

    val_size = int(0.2 * len(full_dataset))
    train_size = len(full_dataset) - val_size

    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    # === 4) Modèle / opti ===
    model = BCFlappyNetStack(in_channels=4, n_actions=2).to(DEVICE)
    print("\n🧠 Modèle BCFlappyNetStack initialisé")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # === 5) Entraînement ===
    n_epochs = 20
    for epoch in range(1, n_epochs + 1):
        # --- TRAIN ---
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
            preds = torch.argmax(logits, dim=1)
            correct += (preds == act_batch).sum().item()
            total += obs_batch.size(0)

        avg_train_loss = train_loss / total
        train_acc = correct / total if total > 0 else 0.0

        # --- VAL ---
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
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == act_batch).sum().item()
                val_total += obs_batch.size(0)

        avg_val_loss = val_loss / val_total if val_total > 0 else 0.0
        val_acc = val_correct / val_total if val_total > 0 else 0.0

        print(
            f"Epoch {epoch}/{n_epochs} | "
            f"Train loss: {avg_train_loss:.4f}, acc: {train_acc:.3f} | "
            f"Val loss: {avg_val_loss:.4f}, acc: {val_acc:.3f}"
        )

    # === 6) Sauvegarde ===
    torch.save(model.state_dict(), "bc_flappy_stack.pt")
    print("\n✅ Modèle BC stack sauvegardé dans bc_flappy_stack.pt")

    # Diagnostique rapide sur les prédictions
    model.eval()
    pred_counts = [0, 0]
    true_counts = [0, 0]
    with torch.no_grad():
        for obs_batch, act_batch in train_loader:
            obs_batch = obs_batch.to(DEVICE)
            act_batch = act_batch.to(DEVICE)
            logits = model(obs_batch)
            preds = torch.argmax(logits, dim=1)
            for a in act_batch.cpu().numpy():
                true_counts[a] += 1
            for p in preds.cpu().numpy():
                pred_counts[p] += 1

    print("Vraies actions (train)   :", true_counts)
    print("Actions prédites (train) :", pred_counts)


if __name__ == "__main__":
    main()
