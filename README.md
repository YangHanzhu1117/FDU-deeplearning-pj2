## Repository Structure

```text
.
├── project_2_2026.lyx       # LyX source file for report compilation
├── run_task1.sh             # Automation script for Task 1 ablation sweep
├── run_task2.sh             # Automation script for Task 2 BN landscape tracking
├── .gitignore               # Strict exclusion matrix for binaries and caches
└── codes/
    ├── Task1_Custom/        # Task 1: CustomCIFARNet Architecture & Sweeps
    │   ├── model.py         # Dynamic backbone supporting residual paths & multiple activations
    │   ├── train.py         # End-to-end training pipeline for 8 distinct configurations
    │   ├── visualize.py     # Metric curve generation and feature interpretability mapping
    │   └── reports/         # Quantitative JSON logs and generated figures (weights isolated)
    └── VGG_BatchNorm/       # Task 2: Operational Physics of Batch Normalization
        ├── VGG_Loss_Landscape.py # Weight perturbation probe mapping coordinate slices
        ├── models/          # Structural configurations
        │   ├── __init__.py
        │   └── vgg.py       # Native VGG vs. VGG+BN network implementations
        ├── utils/           # Mathematical infrastructure for random orthogonal perturbations
        │   ├── __init__.py
        │   └── nn.py
        └── reports/         # Smoothness profile gradients and filled contour surfaces
