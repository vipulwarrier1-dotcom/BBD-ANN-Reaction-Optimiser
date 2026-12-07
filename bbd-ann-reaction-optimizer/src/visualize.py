from pathlib import Path
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt

try:
    from .optimizer import predict_scaled, unscale_predictions
except ImportError:
    from optimizer import predict_scaled, unscale_predictions


def plot_response_surfaces(
    model: dict,
    scaler: dict,
    opt_result: dict,
    factor_cols: list[str],
    response_cols: list[str],
    response_idx: int = 0,
    X_raw: np.ndarray | None = None,
    save_path: str = "assets/response_surface.png",
    resolution: int = 60,
) -> None:
    """
    Generates 2D contour slices for every pair of input factors while holding
    all remaining factors constant at their predicted optimum levels.
    """
    n_factors = len(factor_cols)
    pairs = list(combinations(range(n_factors), 2))
    n_plots = len(pairs)

    ncols = min(3, n_plots)
    nrows = int(np.ceil(n_plots / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 4.3 * nrows), squeeze=False
    )

    best_coded_vec = np.array([opt_result["best_coded"][col] for col in factor_cols])
    grid_1d = np.linspace(-1.0, 1.0, resolution)
    g1, g2 = np.meshgrid(grid_1d, grid_1d)

    for plot_i, (f1, f2) in enumerate(pairs):
        ax = axes[plot_i // ncols][plot_i % ncols]

        slice_X_sc = np.tile(best_coded_vec, (resolution * resolution, 1))
        slice_X_sc[:, f1] = g1.ravel()
        slice_X_sc[:, f2] = g2.ravel()

        preds_sc = predict_scaled(slice_X_sc, model)
        slice_X_real, preds_real = unscale_predictions(slice_X_sc, preds_sc, scaler)

        x1_real = slice_X_real[:, f1].reshape(resolution, resolution)
        x2_real = slice_X_real[:, f2].reshape(resolution, resolution)
        z_real = preds_real[:, response_idx].reshape(resolution, resolution)

        cf = ax.contourf(x1_real, x2_real, z_real, levels=18, cmap="viridis")
        ax.contour(
            x1_real, x2_real, z_real, levels=8, colors="white", linewidths=0.5, alpha=0.5
        )
        fig.colorbar(cf, ax=ax, label=response_cols[response_idx])

        if X_raw is not None:
            ax.scatter(
                X_raw[:, f1],
                X_raw[:, f2],
                c="white",
                edgecolors="black",
                s=24,
                alpha=0.75,
                label="BBD Runs",
            )

        opt_x1 = opt_result["best_params"][factor_cols[f1]]
        opt_x2 = opt_result["best_params"][factor_cols[f2]]
        ax.scatter(
            [opt_x1],
            [opt_x2],
            marker="*",
            s=220,
            c="gold",
            edgecolors="black",
            linewidths=1.0,
            zorder=5,
            label="Optimum",
        )

        ax.set_xlabel(factor_cols[f1])
        ax.set_ylabel(factor_cols[f2])
        ax.set_title(
            f"{factor_cols[f1].split(':')[0]} vs {factor_cols[f2].split(':')[0]}"
        )
        if plot_i == 0:
            ax.legend(loc="best", fontsize=8)

    for empty_i in range(n_plots, nrows * ncols):
        axes[empty_i // ncols][empty_i % ncols].axis("off")

    fig.suptitle(
        f"ANN Response Surface Slices — {response_cols[response_idx]} "
        f"(Peak: {opt_result['predicted_responses'][response_cols[response_idx]]:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_loss(
    model: dict,
    save_path: str = "assets/training_loss.png",
) -> None:
    """
    Plots training loss (MSE + L2 weight decay) across epochs for a single ANN
    or all members of an ANN ensemble alongside the ensemble mean trajectory.
    """
    members = model["members"] if "members" in model else [model]
    histories = [m["loss_history"] for m in members if "loss_history" in m]
    if not histories:
        raise ValueError("Model does not contain 'loss_history' records.")

    loss_matrix = np.asarray(histories, dtype=np.float64)
    epochs = np.arange(1, loss_matrix.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, row in enumerate(loss_matrix):
        label = "Individual ANN Members" if i == 0 and len(loss_matrix) > 1 else None
        ax.plot(epochs, row, color="#4C78A8", alpha=0.28, linewidth=1.0, label=label)

    ax.plot(
        epochs,
        loss_matrix.mean(axis=0),
        color="#E45756",
        linewidth=2.0,
        label="Mean Training Loss",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Regularized MSE Loss (log scale)")
    ax.set_title("Pure-NumPy ANN Ensemble Training Convergence")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")
    plt.tight_layout()

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_loocv_parity(
    y_actual: np.ndarray,
    oof_preds: np.ndarray,
    response_cols: list[str],
    r2_loocv: np.ndarray,
    rmse_loocv: np.ndarray,
    response_idx: int = 0,
    save_path: str = "assets/loocv_parity.png",
) -> None:
    """
    Plots Actual vs. Leave-One-Out Cross-Validation (LOOCV) predicted values
    against the 1:1 parity line in original laboratory units.
    """
    actual = y_actual[:, response_idx]
    pred = oof_preds[:, response_idx]

    lo = min(actual.min(), pred.min()) * 0.97
    hi = max(actual.max(), pred.max()) * 1.03

    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="gray", linewidth=1.2, label="1:1 Ideal Fit")
    ax.scatter(
        actual,
        pred,
        c="#2A9D8F",
        edgecolors="black",
        s=55,
        alpha=0.85,
        label="LOOCV Out-of-Fold Runs",
    )

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Observed {response_cols[response_idx]}")
    ax.set_ylabel(f"LOOCV Predicted {response_cols[response_idx]}")
    ax.set_title(
        f"LOOCV Parity — {response_cols[response_idx]}\n"
        f"(R² = {r2_loocv[response_idx]:.4f} | RMSE = ±{rmse_loocv[response_idx]:.4f})"
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    plt.tight_layout()

    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)