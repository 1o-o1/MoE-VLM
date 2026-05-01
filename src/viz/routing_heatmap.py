# src/viz/routing_heatmap.py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def plot_gate_heatmap(
    X: np.ndarray,
    y: np.ndarray,
    n_experts: int,
    n_layers: int,
    title: str,
    output_path: str,
) -> None:
    """
    Side-by-side heatmap: mean gate weights for hallucinated vs. grounded tokens.
    X: (n_tokens, n_layers * n_experts)
    y: (n_tokens,) binary
    """
    hal_mean = X[y == 1].mean(axis=0).reshape(n_layers, n_experts)
    gnd_mean = X[y == 0].mean(axis=0).reshape(n_layers, n_experts)
    diff = hal_mean - gnd_mean

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, data, label in zip(
        axes,
        [hal_mean, gnd_mean, diff],
        ["Hallucinated", "Grounded", "Δ (Hal - Gnd)"],
    ):
        sns.heatmap(
            data,
            ax=ax,
            cmap="RdBu_r" if "Δ" in label else "Blues",
            xticklabels=[f"E{i}" for i in range(n_experts)],
            yticklabels=[f"L{i}" for i in range(n_layers)],
            annot=n_experts <= 8,
            fmt=".2f",
        )
        ax.set_title(label)
        ax.set_xlabel("Expert Index")
        ax.set_ylabel("Layer")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap to {output_path}")
