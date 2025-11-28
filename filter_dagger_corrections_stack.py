import numpy as np
import argparse
import sys
import os


def load_dagger_full(path):
    print(f"📂 Chargement DAgger complet : {path}")
    data = np.load(path, allow_pickle=True)

    required = ["observations", "actions", "agent_actions"]
    for k in required:
        if k not in data:
            print(f"❌ {path} doit contenir {required}")
            sys.exit(1)

    obs = data["observations"]       # (N, H, W, 4) ou (N,4,H,W)
    actions = data["actions"]        # expert
    agent_actions = data["agent_actions"]  # IA

    print("  obs shape        :", obs.shape)
    print("  actions shape    :", actions.shape)
    print("  agent_actions    :", agent_actions.shape)

    if obs.ndim != 4:
        print("❌ observations DAgger doivent être 4D")
        sys.exit(1)

    # (N,H,W,4) -> (N,4,H,W)
    if obs.shape[-1] == 4:
        print("  Format obs: (N,H,W,4) -> transpose en (N,4,H,W)")
        obs = np.transpose(obs, (0, 3, 1, 2))
    elif obs.shape[1] == 4:
        print("  Format obs: (N,4,H,W) ✅")
    else:
        print(f"❌ Shape obs DAgger incomprise: {obs.shape}")
        sys.exit(1)

    return obs, actions, agent_actions


def load_bc_dataset(path):
    print(f"📂 Chargement dataset BC / standard : {path}")
    data = np.load(path, allow_pickle=True)

    if "observations" in data:
        obs = data["observations"]
    elif "obs" in data:
        obs = data["obs"]
    else:
        print(f"❌ {path} ne contient ni 'observations' ni 'obs'")
        sys.exit(1)

    if "actions" not in data:
        print(f"❌ {path} ne contient pas 'actions'")
        sys.exit(1)

    actions = data["actions"]

    print("  obs shape :", obs.shape)
    print("  actions   :", actions.shape)

    if obs.ndim != 4:
        print("❌ observations doivent être 4D")
        sys.exit(1)

    # (N,H,W,4) -> (N,4,H,W)
    if obs.shape[-1] == 4:
        print("  Format obs: (N,H,W,4) -> transpose en (N,4,H,W)")
        obs = np.transpose(obs, (0, 3, 1, 2))
    elif obs.shape[1] == 4:
        print("  Format obs: (N,4,H,W) ✅")
    else:
        print(f"❌ Shape obs BC incomprise: {obs.shape}")
        sys.exit(1)

    return obs, actions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dagger",
        type=str,
        required=True,
        help="Dataset DAgger complet (.npz) avec observations, actions, agent_actions",
    )
    parser.add_argument(
        "--bc",
        type=str,
        nargs="*",
        default=[],
        help="Liste de datasets BC / anciens (.npz) à fusionner avec les corrections",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="demos_flappy_stack_corrections_merged.npz",
        help="Nom du fichier de sortie .npz",
    )
    args = parser.parse_args()

    if not os.path.exists(args.dagger):
        print(f"❌ Fichier DAgger introuvable : {args.dagger}")
        sys.exit(1)

    # === 1) Charger le DAgger complet ===
    obs_dag, actions_dag, agent_actions = load_dagger_full(args.dagger)

    # === 2) Filtrer uniquement les corrections ===
    corrections_mask = (actions_dag != agent_actions)
    num_corr = np.sum(corrections_mask)
    total = len(actions_dag)

    print(f"\n🔎 Corrections détectées : {num_corr} / {total} ({num_corr/total*100:.1f} %)")

    obs_corr = obs_dag[corrections_mask]
    actions_corr = actions_dag[corrections_mask]

    print("  Shape obs corrections :", obs_corr.shape)
    print("  Shape actions corr    :", actions_corr.shape)

    all_obs = [obs_corr]
    all_actions = [actions_corr]

    # === 3) Ajouter les datasets BC si fournis ===
    for bc_path in args.bc:
        if not os.path.exists(bc_path):
            print(f"⚠️ Dataset BC introuvable, ignoré : {bc_path}")
            continue
        obs_bc, actions_bc = load_bc_dataset(bc_path)
        all_obs.append(obs_bc)
        all_actions.append(actions_bc)

    # === 4) Fusionner et sauvegarder ===
    merged_obs = np.concatenate(all_obs, axis=0)
    merged_actions = np.concatenate(all_actions, axis=0)

    print("\n🔗 Fusion finale :")
    print("  observations :", merged_obs.shape)
    print("  actions      :", merged_actions.shape)
    print(f"  Stats actions : 0 -> {np.sum(merged_actions==0)}, 1 -> {np.sum(merged_actions==1)}")

    np.savez_compressed(
        args.output,
        observations=merged_obs,
        actions=merged_actions,
    )

    print(f"\n✅ Dataset 'corrections + BC' sauvegardé dans : {args.output}")


if __name__ == "__main__":
    main()
