# convergence_analyzer.py
# Analyse des datasets, corrections DAgger et performances du modèle Flappy Bird

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings

warnings.filterwarnings("ignore")

# Configuration graphiques et dossier de sortie
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

PLOTS_DIR = "analysis_plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=== Analyse Flappy Bird - Imitation Learning (BC + DAgger) ===\n")


def load_and_analyze_dataset(filepath, dataset_name):
    """Charge un dataset .npz et affiche quelques statistiques de base."""
    print(f"\n--- Analyse Dataset : {dataset_name} ---")
    if not os.path.exists(filepath):
        print(f"Fichier introuvable : {filepath}")
        return None

    try:
        data = np.load(filepath, allow_pickle=True)
        print("Clés disponibles :", list(data.keys()))

        if "observations" in data:
            obs = data["observations"]
            print("Shape observations :", obs.shape)
            print("Type observations   :", obs.dtype)
            print(f"Plage valeurs pixels : [{obs.min()}, {obs.max()}]")

        if "actions" in data:
            actions = data["actions"]
            counts = Counter(actions)
            total = len(actions)
            print("Nombre total d'étapes :", total)
            print("Distribution actions   :", dict(counts))
            flap_rate = counts[1] / total * 100 if 1 in counts else 0.0
            print(f"Taux d'action=1 (flap) : {flap_rate:.2f}%")

        if "agent_actions" in data:
            expert = data["actions"]
            agent = data["agent_actions"]
            corrections = np.sum(expert != agent)
            corr_rate = corrections / len(expert) * 100
            print(
                f"Taux de corrections DAgger : {corr_rate:.2f}% "
                f"({corrections}/{len(expert)})"
            )

        return data

    except Exception as e:
        print("Erreur pendant le chargement/analyse :", e)
        return None


def plot_action_distributions(datasets):
    """Affiche et sauvegarde la distribution des actions pour chaque dataset."""
    n = len(datasets)
    if n == 0:
        print("Aucun dataset à tracer pour les actions.")
        return

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for idx, (name, data) in enumerate(datasets.items()):
        if "actions" not in data:
            continue

        actions = data["actions"]
        counts = Counter(actions)
        total = len(actions)

        ax = axes[idx]
        ax.bar(
            counts.keys(),
            counts.values(),
            color=["#6aa9ff", "#ff857a"],
            alpha=0.7,
        )
        ax.set_title(f"{name} - Actions (0=NoOp, 1=Flap)")
        ax.set_xticks([0, 1])
        ax.set_xlabel("Action")
        ax.set_ylabel("Nombre")

        for action, c in counts.items():
            ax.text(
                action,
                c + total * 0.01,
                f"{c / total * 100:.1f}%",
                ha="center",
                fontweight="bold",
            )

    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, "action_distributions.png")
    plt.savefig(out_path)
    print(f"Figure sauvegardée : {out_path}")
    plt.show()


def analyze_dagger_corrections(dagger_data):
    """Analyse détaillée des corrections DAgger et génère des graphiques."""
    if dagger_data is None or "agent_actions" not in dagger_data:
        print("Dataset DAgger complet non disponible ou incomplet.")
        return None

    expert = dagger_data["actions"]
    agent = dagger_data["agent_actions"]

    corrections_mask = expert != agent
    total_steps = len(expert)
    total_corrections = int(corrections_mask.sum())
    correction_rate = total_corrections / total_steps * 100

    c_0_1 = np.sum((agent == 0) & (expert == 1))
    c_1_0 = np.sum((agent == 1) & (expert == 0))

    print("\n--- Analyse Corrections DAgger ---")
    print(f"Total étapes           : {total_steps}")
    print(f"Total corrections      : {total_corrections} ({correction_rate:.2f}%)")
    print(f"Corrections 0 -> 1     : {c_0_1} (manque flap)")
    print(f"Corrections 1 -> 0     : {c_1_0} (flap inutile)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(
        ["Manque Flap (0→1)", "Flap Inutile (1→0)"],
        [c_0_1, c_1_0],
        color=["red", "orange"],
        alpha=0.7,
    )
    axes[0].set_title("Types de corrections humaines")
    axes[0].set_ylabel("Nombre de corrections")

    for i, c in enumerate([c_0_1, c_1_0]):
        axes[0].text(i, c + 0.5, str(c), ha="center", fontweight="bold")

    axes[1].plot(
        np.arange(total_steps),
        corrections_mask.astype(int),
        "r.",
        markersize=2,
        alpha=0.5,
    )
    axes[1].set_title("Corrections dans le temps")
    axes[1].set_xlabel("Index étape")
    axes[1].set_ylabel("Correction (1=oui)")

    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, "dagger_corrections.png")
    plt.savefig(out_path)
    print(f"Figure sauvegardée : {out_path}")
    plt.show()

    return corrections_mask


def visualize_sample_frames(datasets, num=3):
    """Affiche quelques frames de chaque dataset et sauvegarde les figures."""
    for name, data in datasets.items():
        if "observations" not in data:
            continue

        obs = data["observations"]
        print(f"\nVisualisation de frames pour : {name}")
        print("Shape observations :", obs.shape)

        if obs.ndim != 4:
            print("Format non supporté pour la visualisation :", obs.shape)
            continue

        if obs.shape[1] == 4:  # (N, 4, H, W)
            frames = obs[:num, -1, :, :]
        elif obs.shape[-1] == 4:  # (N, H, W, 4)
            frames = obs[:num, :, :, -1]
        else:
            print("Format non reconnu :", obs.shape)
            continue

        fig, axes = plt.subplots(1, num, figsize=(4 * num, 4))
        if num == 1:
            axes = [axes]

        for i in range(num):
            axes[i].imshow(frames[i], cmap="gray")
            axes[i].set_title(f"{name} - Sample {i + 1}")
            axes[i].axis("off")

        plt.tight_layout()
        out_path = os.path.join(
            PLOTS_DIR,
            f"frames_{name.replace(' ', '_')}.png",
        )
        plt.savefig(out_path)
        print(f"Figure sauvegardée : {out_path}")
        plt.show()


def analyze_model_performance():
    """
    Analyse les performances du modèle à partir d'une série d'épisodes
    typiques observés avec play_bc_stack.py.
    Les scores et flaps sont renseignés manuellement.
    """

    scores = [
        5.80, 6.49, 4.01, 0.49,
        4.61, 5.67, 5.62, 1.60,
        4.67, 4.18, 6.55, 4.63,
        4.84, 0.99,
    ]

    flaps = [
        8, 8, 9, 13,
        7, 8, 8, 14,
        7, 8, 8, 8,
        8, 13,
    ]

    episodes = list(range(1, len(scores) + 1))

    # Approximation du nombre de tuyaux passés
    pipes = [1 if s >= 5.5 else 0 for s in scores]

    df = pd.DataFrame(
        {
            "Episode": episodes,
            "Score": scores,
            "Pipes_Passed": pipes,
            "Flaps": flaps,
        }
    )

    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    axs[0, 0].plot(df["Episode"], df["Score"], marker="o")
    axs[0, 0].axhline(
        df["Score"].mean(),
        color="red",
        linestyle="--",
        label=f"Moyenne: {df['Score'].mean():.2f}",
    )
    axs[0, 0].set_title("Score par épisode")
    axs[0, 0].set_xlabel("Épisode")
    axs[0, 0].set_ylabel("Score")
    axs[0, 0].legend()
    axs[0, 0].grid(alpha=0.3)

    axs[0, 1].bar(
        df["Episode"],
        df["Pipes_Passed"],
        alpha=0.7,
        color="lightgreen",
    )
    axs[0, 1].axhline(
        df["Pipes_Passed"].mean(),
        color="red",
        linestyle="--",
        label=f"Moyenne: {df['Pipes_Passed'].mean():.2f}",
    )
    axs[0, 1].set_title("Tuyaux passés par épisode (approximation)")
    axs[0, 1].set_xlabel("Épisode")
    axs[0, 1].set_ylabel("Tuyaux passés")
    axs[0, 1].legend()
    axs[0, 1].grid(alpha=0.3)

    axs[1, 0].plot(
        df["Episode"],
        df["Flaps"],
        marker="s",
        color="purple",
    )
    axs[1, 0].axhline(
        df["Flaps"].mean(),
        color="red",
        linestyle="--",
        label=f"Moyenne: {df['Flaps'].mean():.2f}",
    )
    axs[1, 0].set_title("Flaps par épisode")
    axs[1, 0].set_xlabel("Épisode")
    axs[1, 0].set_ylabel("Flaps")
    axs[1, 0].legend()
    axs[1, 0].grid(alpha=0.3)

    axs[1, 1].plot(
        df["Episode"],
        df["Score"].cumsum(),
        marker="^",
        color="orange",
    )
    axs[1, 1].set_title("Score cumulatif (visualisation)")
    axs[1, 1].set_xlabel("Épisode")
    axs[1, 1].set_ylabel("Score cumulatif")
    axs[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, "model_performance.png")
    plt.savefig(out_path)
    print(f"Figure sauvegardée : {out_path}")
    plt.show()

    print("\n--- Statistiques de performance (approximation) ---")
    print(f"Score moyen          : {df['Score'].mean():.2f}")
    print(f"Tuyaux moyens        : {df['Pipes_Passed'].mean():.2f}")
    print(f"Flaps moyens         : {df['Flaps'].mean():.2f}")
    print(f"Score écart-type     : {df['Score'].std():.2f}")

    return df


def compare_bc_dagger_performance():
    """
    Compare de manière qualitative BC initial vs BC + DAgger.
    Les valeurs sont illustratives et résument la tendance observée.
    """

    comparison_data = {
        "Phase": ["BC Initial", "BC + DAgger (corrections)"],
        "Score_Moyen": [2.0, 5.0],
        "Pipes_Moyens": [0.2, 0.8],
    }

    df = pd.DataFrame(comparison_data)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(df["Phase"], df["Score_Moyen"], color="skyblue", alpha=0.7)
    axes[0].set_title("Score moyen par phase")
    axes[0].set_ylabel("Score moyen")
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(df["Phase"], df["Pipes_Moyens"], color="lightgreen", alpha=0.7)
    axes[1].set_title("Tuyaux moyens par phase (approx.)")
    axes[1].set_ylabel("Tuyaux moyens")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, "bc_vs_dagger.png")
    plt.savefig(out_path)
    print(f"Figure sauvegardée : {out_path}")
    plt.show()

    print("\n--- Comparaison BC vs BC+DAgger (approximative) ---")
    delta_score = df["Score_Moyen"].iloc[1] - df["Score_Moyen"].iloc[0]
    delta_pipes = df["Pipes_Moyens"].iloc[1] - df["Pipes_Moyens"].iloc[0]
    print(f"Gain score moyen      : {delta_score:.2f}")
    print(f"Gain tuyaux moyens    : {delta_pipes:.2f}")

    return df


def export_analysis_results(datasets, perf_df, comp_df):
    """Exporte un résumé des principales métriques dans des fichiers CSV."""
    summary_rows = []

    for name, data in datasets.items():
        row = {"Dataset": name}
        if "actions" in data:
            actions = data["actions"]
            row["N_steps"] = len(actions)
            row["Flap_rate_%"] = float(np.sum(actions == 1) / len(actions) * 100)
        else:
            row["N_steps"] = 0
            row["Flap_rate_%"] = 0.0

        if "agent_actions" in data:
            expert = data["actions"]
            agent = data["agent_actions"]
            row["Dagger_corr_rate_%"] = float(
                np.sum(expert != agent) / len(expert) * 100
            )
        else:
            row["Dagger_corr_rate_%"] = 0.0

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    if perf_df is not None and not perf_df.empty:
        perf_summary = {
            "Perf_Score_mean": perf_df["Score"].mean(),
            "Perf_Score_std": perf_df["Score"].std(),
            "Perf_Pipes_mean": perf_df["Pipes_Passed"].mean(),
            "Perf_Flaps_mean": perf_df["Flaps"].mean(),
        }
    else:
        perf_summary = {
            "Perf_Score_mean": 0.0,
            "Perf_Score_std": 0.0,
            "Perf_Pipes_mean": 0.0,
            "Perf_Flaps_mean": 0.0,
        }

    for k, v in perf_summary.items():
        summary_df[k] = v

    summary_path = "flappy_convergence_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nRésumé global exporté dans : {summary_path}")

    if perf_df is not None and not perf_df.empty:
        perf_path = "flappy_episode_performance.csv"
        perf_df.to_csv(perf_path, index=False)
        print(f"Détails par épisode exportés dans : {perf_path}")

    if comp_df is not None and not comp_df.empty:
        comp_path = "flappy_bc_vs_dagger.csv"
        comp_df.to_csv(comp_path, index=False)
        print(f"Comparaison BC vs DAgger exportée dans : {comp_path}")


if __name__ == "__main__":
    datasets_paths = {
        "BC Initial": "demos_flappy_stack.npz",
        "DAgger Complet": "demos_flappy_stack_dagger_full.npz",
        "Corrections Seules": "demos_flappy_stack_corrections_only.npz",
    }

    loaded_datasets = {}
    for name, path in datasets_paths.items():
        data = load_and_analyze_dataset(path, name)
        if data is not None:
            loaded_datasets[name] = data

    plot_action_distributions(loaded_datasets)
    visualize_sample_frames(loaded_datasets, num=3)

    if "DAgger Complet" in loaded_datasets:
        _ = analyze_dagger_corrections(loaded_datasets["DAgger Complet"])

    perf_df = analyze_model_performance()
    comp_df = compare_bc_dagger_performance()
    export_analysis_results(loaded_datasets, perf_df, comp_df)

    print(
        "\n=== Analyse terminée. Les figures sont dans le dossier 'analysis_plots'. ==="
    )
