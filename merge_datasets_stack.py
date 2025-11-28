import numpy as np
import argparse
import sys


def load_dataset(path):
    print(f"   ➤ Lecture : {path}")
    data = np.load(path, allow_pickle=True)

    # Vérification des clés
    if "observations" not in data or "actions" not in data:
        print(f"❌ ERREUR : {path} ne contient pas 'observations' et 'actions'")
        sys.exit(1)

    obs = data["observations"]
    actions = data["actions"]

    # Vérification des dimensions
    if obs.ndim != 4:
        print(f"❌ ERREUR : observations dans {path} doivent être 4D, obtenu {obs.ndim}D")
        sys.exit(1)

    # Format (N,4,H,W)
    if obs.shape[1] == 4:
        print("     Format détecté : (N,4,H,W) ✅")

    # Format (N,H,W,4)
    elif obs.shape[-1] == 4:
        print("     Format détecté : (N,H,W,4) -> transposition en (N,4,H,W) ✅")
        obs = np.transpose(obs, (0, 3, 1, 2))

    else:
        print(f"❌ Impossible de comprendre les canaux dans {path}, shape={obs.shape}")
        sys.exit(1)

    return obs, actions



def save_dataset(path, obs, actions):
    np.savez_compressed(path, observations=obs, actions=actions)
    print(f"\n✅ Dataset fusionné sauvegardé dans : {path}")
    print(f"   Total exemples : {len(obs)}")
    print(f"   Stats actions : 0 -> {np.sum(actions==0)}, 1 -> {np.sum(actions==1)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=str, help="Nom du fichier .npz de sortie")
    parser.add_argument("inputs", nargs="+", help="Liste des datasets à fusionner (npz)")
    args = parser.parse_args()

    print("\n📥 Fusion des datasets...\n")

    all_obs = []
    all_actions = []

    for ds_path in args.inputs:
        obs, actions = load_dataset(ds_path)
        all_obs.append(obs)
        all_actions.append(actions)

    # Fusion
    print("\n🔗 Fusion des tableaux...")
    merged_obs = np.concatenate(all_obs, axis=0)
    merged_actions = np.concatenate(all_actions, axis=0)

    print("   ➤ Done.")

    # Sauvegarde
    save_dataset(args.output, merged_obs, merged_actions)


if __name__ == "__main__":
    main()
