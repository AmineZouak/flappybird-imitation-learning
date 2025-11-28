# Flappy Bird – Imitation Learning (Behavior Cloning + DAgger)

This project implements an Imitation Learning pipeline to control the Flappy Bird game.  
The agent is trained using:

- **Behavior Cloning (BC):** supervised learning from human demonstrations  
- **DAgger (Dataset Aggregation):** interactive human corrections to improve the policy  

The model operates directly on image-based observations (grayscale, resized to 84×84, stacked over 4 frames).


============================================================
1. Installation and Environment Setup
============================================================

Create the Conda environment:

    conda create -n flappy311 python=3.11
    conda activate flappy311

Install dependencies:

    pip install -r requirements.txt

Verify Python path:

    where python


============================================================
2. Project Structure
============================================================

Main components of the repository:

    record_demos_stack.py                # human demonstration recording
    train_bc_stack.py                    # Behavior Cloning training
    play_bc_stack.py                     # play using BC model
    dagger_collect_stack.py              # interactive DAgger data collection
    filter_dagger_corrections_stack.py   # extract expert-vs-agent mismatches
    merge_datasets_stack.py              # merge multiple datasets
    Convergence_analyzer.py              # automated performance analysis
    flappy_bird_env/                     # custom Flappy Bird Gymnasium environment


============================================================
3. End-to-End Training Pipeline
============================================================

-------------------------
Phase 1 — Human Demonstrations (BC)
-------------------------

Record human gameplay:

    python record_demos_stack.py

Output:
    demos_flappy_stack.npz

-------------------------
Phase 2 — Behavior Cloning Training
-------------------------

    python train_bc_stack.py --dataset demos_flappy_stack.npz

Output:
    bc_flappy_stack.pt

-------------------------
Phase 3 — DAgger Data Collection
-------------------------

    python dagger_collect_stack.py

Controls:
    SPACE   = force jump     (expert = 1)  
    LSHIFT  = force no-jump  (expert = 0)  
    no input = follow agent action (model considered expert)  

Output:
    demos_flappy_stack_dagger_full.npz

-------------------------
Phase 4 — Extract Human Corrections
-------------------------

Corrections only:

    python filter_dagger_corrections_stack.py \
        --dagger demos_flappy_stack_dagger_full.npz \
        --output corrections_only.npz

Corrections + BC demonstrations:

    python filter_dagger_corrections_stack.py \
        --dagger demos_flappy_stack_dagger_full.npz \
        --bc demos_flappy_stack.npz \
        --output corrections_plus_bc.npz

-------------------------
Phase 5 — Retraining
-------------------------

    python train_bc_stack.py --dataset corrections_plus_bc.npz

-------------------------
Phase 6 — Evaluation
-------------------------

    python play_bc_stack.py


============================================================
4. Automatic Analysis and Visualization
============================================================

The script below generates:

- action distribution plots  
- DAgger correction statistics  
- frame visualization  
- performance metrics  
- BC vs DAgger comparison  
- exported CSV summaries  

Run:

    python Convergence_analyzer.py

Outputs:

    analysis_plots/
    flappy_convergence_summary.csv
    flappy_episode_performance.csv
    flappy_bc_vs_dagger.csv


============================================================
5. Observed Performance Summary
============================================================

Across multiple evaluation runs (~15 episodes):

- stable flight behavior  
- first pipe is passed occasionally  
- typical score between **4 and 6**  
- never more than one pipe successfully passed  

Limitations are mainly due to:

- very low number of useful DAgger corrections (~3%)
- game difficulty with pixel-only observations
- absence of reinforcement learning
- no high-level features (pipe distance, vertical speed, etc.)


============================================================
6. Potential Improvements
============================================================

To surpass the current results, possible improvements include:

- collecting more targeted DAgger corrections
- adding a reinforcement learning phase (e.g., PPO)
- augmenting observations with engineered features
- increasing the size and diversity of the BC dataset

