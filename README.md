# Flappy Bird Env

<p align="center">
    <img src="https://raw.githubusercontent.com/robertoschiavone/flappy-bird-env/main/flappy-bird.gif"
        alt="flappy bird"/>
</p>

<README — Projet Flappy Bird : Imitation Learning + DAgger
=========================================================

1. Environnement
=========================================================
Toujours commencer par activer l’environnement conda :

    conda activate flappy311

Vérification :

    where python

Résultat attendu :

    C:\Users\amine\anaconda3\envs\flappy311\python.exe


2. Scripts du projet
=========================================================

A) record_demos_stack.py
---------------------------------------------------------
Fonction :
    Collecte manuelle de démonstrations humaines avec preprocessing complet :
    - grayscale
    - resize 84x84
    - stack de 4 frames
    - enregistrement des actions humaines (0 ou 1)

Produit :
    demos_flappy_stack.npz
Format :
    observations : (N, 4, 84, 84)
    actions      : (N,)

Usage :
    python record_demos_stack.py


B) check_demos.py
---------------------------------------------------------
Fonction :
    Vérifie la validité du dataset :
    - shape
    - distribution actions
    - cohérence du stack

Usage :
    python check_demos.py


C) train_bc_stack.py
---------------------------------------------------------
Fonction :
    Entraînement Behaviour Cloning (BC) avec 4 frames en entrée.

Entrée :
    n’importe quel dataset .npz contenant :
    observations : (N,4,84,84)
    actions : (N,)

Sortie :
    bc_flappy_stack.pt

Usage simple :
    python train_bc_stack.py

Usage avec dataset personnalisé :
    python train_bc_stack.py --dataset fichier.npz


D) play_bc_stack.py
---------------------------------------------------------
Fonction :
    Fait jouer le modèle Behaviour Cloning entraîné.

Produit :
    - debug_frames/debug_play_raw.png
    - debug_frames/debug_play_preproc.png
    - scores par épisode

Usage :
    python play_bc_stack.py


E) dagger_collect_stack.py
---------------------------------------------------------
Fonction :
    Collecte DAgger complète.
    L’IA joue, l’humain peut corriger en temps réel.

Actions humano-IA correctement gérées :
    - Agent joue par défaut
    - Space = forcer saut (expert=1)
    - LSHIFT = forcer non-saut (expert=0)
    - Si aucune touche = l’IA est considérée comme expert

Produit :
    demos_flappy_stack_dagger_full.npz
Contient :
    observations   : (N,84,84,4)
    actions        : actions EXPERT
    agent_actions  : actions IA (pour détecter les erreurs)

Usage :
    python dagger_collect_stack.py


F) filter_dagger_corrections_stack.py
---------------------------------------------------------
Fonction :
    Filtre uniquement les corrections du dataset DAgger :
    expert_action != agent_action

Optionnel :
    Ajoute automatiquement un ou plusieurs datasets BC existants.

Usage (corrections seules) :
    python filter_dagger_corrections_stack.py --dagger demos_flappy_stack_dagger_full.npz --output corrections_only.npz

Usage (corrections + dataset BC) :
    python filter_dagger_corrections_stack.py --dagger demos_flappy_stack_dagger_full.npz --bc demos_flappy_stack.npz --output corrections_plus_bc.npz


G) merge_datasets_stack.py
---------------------------------------------------------
Fonction :
    Fusionne plusieurs fichiers npz (DAgger, BC, autres).

Usage :
    python merge_datasets_stack.py output_file.npz file1.npz file2.npz ...


3. Workflow complet
=========================================================

Phase 1 : Collecte manuelle
---------------------------------------------------------
1) Enregistrer des démonstrations humaines :
       python record_demos_stack.py

2) Vérifier le dataset :
       python check_demos.py


Phase 2 : Behaviour Cloning (BC)
---------------------------------------------------------
3) Entraîner le modèle :
       python train_bc_stack.py

4) Tester le modèle :
       python play_bc_stack.py


Phase 3 : DAgger (interactive correction)
---------------------------------------------------------
5) Lancer la collecte DAgger :
       python dagger_collect_stack.py

6) Extraire uniquement les corrections :
       python filter_dagger_corrections_stack.py --dagger demos_flappy_stack_dagger_full.npz --output corrections_only.npz

(Optionnel) Fusionner corrections + BC :
       python filter_dagger_corrections_stack.py --dagger demos_flappy_stack_dagger_full.npz --bc demos_flappy_stack.npz --output corrections_plus_bc.npz

7) Réentraîner sur le dataset filtré :
       python train_bc_stack.py --dataset corrections_plus_bc.npz

8) Retester :
       python play_bc_stack.py

Répéter ces étapes jusqu’à stabilisation.


4. Fonctionnement attendu
=========================================================

record_demos_stack.py :
    Doit créer un dataset propre, stacké correctement.

train_bc_stack.py :
    La loss doit descendre.
    La précision train/val doit augmenter.

play_bc_stack.py :
    L’IA doit se maintenir en vol, sauter parfois, mais peut encore être approximative.

dagger_collect_stack.py :
    L’IA joue
    L’humain ne corrige que lorsqu’elle fait une erreur
    Le script enregistre également :
        agent_actions (actions IA)
        actions (actions expert)

filter_dagger_corrections_stack.py :
    Extrait uniquement les frames où l’humain n’est pas d’accord avec l’IA.
    C’est essentiel pour DAgger.


5. Résultats obtenus et analyse de performance
=========================================================

Après plusieurs cycles BC + DAgger, les performances observées sont les suivantes :

Moyennes typiques (sur ~15 épisodes) :
    Score moyen : entre 4.0 et 6.5 points
    Nombre de flaps : environ 7 à 10 par run
    Passage moyen de tuyaux : 0 à 1
    Passage maximal observé : rarement 1, jamais plus de 1

Comportement du modèle :
- Le modèle réussit parfois à s’aligner correctement sur le premier tuyau.
- Le modèle échoue régulièrement juste avant ou juste après l’entrée du premier tuyau.
- L’IA vole trop haut ou trop bas suivant les runs (instabilité).
- Le modèle ne parvient pas à généraliser des trajectoires très fines sur plusieurs obstacles d’affilée.
- Le score varie entre 0.4 et 7 selon les runs.

Principale limitation observée :
    L’IA parvient à maintenir un vol stable,
    mais ne maîtrise pas encore le contrôle précis nécessaire
    pour passer une séquence de plusieurs tuyaux successifs.

Ce résultat est cohérent avec :
- le faible nombre de corrections utiles dans DAgger (environ 3 % des transitions),
- la difficulté du jeu,
- l’absence d’optimisation RL (uniquement imitation),
- l’absence de features haut-niveau (distance tuyau, vitesse verticale, etc.).


6. Conclusion
=========================================================

Le pipeline complet fonctionne :
- Préprocessing correct
- BC sur 4 frames
- DAgger interactif
- Filtrage des corrections
- Réentraînement sur données améliorées

Le modèle atteint un niveau "jouable", mais limité :
- vol stable
- passe parfois un tuyau
- échoue systématiquement à en passer plusieurs

Pour dépasser une seule ouverture de tuyau, il faudrait :
- davantage de corrections DAgger,
- ou intégrer un apprentissage par renforcement,
- ou fournir des features supplémentaires au réseau.

