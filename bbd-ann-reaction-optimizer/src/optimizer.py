from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# STEP 0: UNIVERSAL DATA LOADER & SANITIZER
# ==============================================================================
def load_experiment_data(
    file_path: str,
    drop_cols: tuple[str, ...] = ("Run", "Std", "Block"),
    save_clean_csv: str | None = None,
) -> pd.DataFrame:
    """
    Loads a BBD/RSM CSV or Excel file, resolves encoding issues, drops metadata
    columns, strips parenthetical coded values like '4 (?1)', and converts all
    remaining columns to numeric floats.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find file: {path}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        for enc in ("utf-8", "cp1252", "latin1"):
            try:
                df = pd.read_csv(path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"Unable to decode {path} with utf-8, cp1252, or latin1.")

    df.columns = [col.strip() for col in df.columns]
    drop_lookup = {col.lower() for col in drop_cols}
    cols_to_remove = [col for col in df.columns if col.lower() in drop_lookup]
    df = df.drop(columns=cols_to_remove)

    for col in df.columns:
        if df[col].dtype == "object":
            cleaned = (
                df[col]
                .astype(str)
                .str.replace(r"\s*\(.*?\)", "", regex=True)
                .str.strip()
            )
            df[col] = pd.to_numeric(cleaned, errors="raise").astype(float)
        else:
            df[col] = df[col].astype(float)

    if save_clean_csv:
        Path(save_clean_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_clean_csv, index=False, encoding="utf-8")

    return df


# ==============================================================================
# STEP 1: DYNAMIC VALIDATION & EXTRACTION OF X AND y
# ==============================================================================
def prepare_xy_matrices(
    df: pd.DataFrame,
    factor_cols: list[str],
    response_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Validates factor and response columns, checks for missing values, and
    extracts 2D NumPy matrices X (inputs) and y (targets) with metadata.
    """
    missing_factors = [c for c in factor_cols if c not in df.columns]
    missing_responses = [c for c in response_cols if c not in df.columns]

    if missing_factors:
        raise KeyError(
            f"Factor column(s) not found: {missing_factors}. "
            f"Available columns: {df.columns.tolist()}"
        )
    if missing_responses:
        raise KeyError(
            f"Response column(s) not found: {missing_responses}. "
            f"Available columns: {df.columns.tolist()}"
        )

    overlap = set(factor_cols).intersection(response_cols)
    if overlap:
        raise ValueError(f"Columns cannot be both factor and response: {overlap}")

    selected = df[factor_cols + response_cols]
    if selected.isna().any().any():
        bad_rows = selected[selected.isna().any(axis=1)].index.tolist()
        raise ValueError(
            f"Found missing (NaN) values in row indices {bad_rows}. "
            "Fill or drop incomplete runs before training."
        )

    X = df[factor_cols].to_numpy(dtype=np.float64)
    y = df[response_cols].to_numpy(dtype=np.float64)

    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    metadata = {
        "n_runs": X.shape[0],
        "n_inputs": X.shape[1],
        "n_outputs": y.shape[1],
        "factor_cols": list(factor_cols),
        "response_cols": list(response_cols),
    }
    return X, y, metadata


# ==============================================================================
# STEP 2: AUTOMATIC MIN-MAX SCALING & UNSCALING
# ==============================================================================
def scale_experiment_data(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Scales raw experimental factors X to [-1, 1] and responses y to [0, 1].
    """
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X_span = np.where((X_max - X_min) == 0, 1.0, X_max - X_min)

    y_min = y.min(axis=0)
    y_max = y.max(axis=0)
    y_span = np.where((y_max - y_min) == 0, 1.0, y_max - y_min)

    X_scaled = 2.0 * (X - X_min) / X_span - 1.0
    y_scaled = (y - y_min) / y_span

    scaler = {
        "X_min": X_min,
        "X_span": X_span,
        "y_min": y_min,
        "y_span": y_span,
    }
    return X_scaled, y_scaled, scaler


def unscale_predictions(
    X_scaled: np.ndarray,
    y_scaled: np.ndarray,
    scaler: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Converts scaled [-1, 1] inputs and [0, 1] predictions back to real lab units.
    """
    X_real = scaler["X_min"] + ((X_scaled + 1.0) / 2.0) * scaler["X_span"]
    y_real = scaler["y_min"] + y_scaled * scaler["y_span"]
    return X_real, y_real


# ==============================================================================
# STEP 3: DYNAMIC TANH NEURAL NETWORK & MULTI-SEED ENSEMBLE
# ==============================================================================
def predict_scaled(X_scaled: np.ndarray, model: dict) -> np.ndarray:
    """
    Runs a forward pass for either a single trained ANN or an ensemble of ANNs.
    """
    if "members" in model:
        preds = [
            np.tanh(X_scaled @ m["W1"] + m["b1"]) @ m["W2"] + m["b2"]
            for m in model["members"]
        ]
        return np.mean(preds, axis=0)

    h = np.tanh(X_scaled @ model["W1"] + model["b1"])
    return h @ model["W2"] + model["b2"]


def train_bbd_ann(
    X_scaled: np.ndarray,
    y_scaled: np.ndarray,
    hidden_nodes: int | None = None,
    lr: float = 0.08,
    epochs: int = 4000,
    reg: float = 0.002,
    seed: int = 42,
) -> dict:
    """
    Trains a single-hidden-layer tanh neural network with L2 weight decay.
    """
    _, n_inputs = X_scaled.shape
    n_outputs = y_scaled.shape[1]

    if hidden_nodes is None:
        hidden_nodes = max(3, min(8, n_inputs))

    rng = np.random.default_rng(seed)
    W1 = rng.normal(scale=np.sqrt(1.0 / n_inputs), size=(n_inputs, hidden_nodes))
    b1 = np.zeros(hidden_nodes, dtype=np.float64)
    W2 = rng.normal(scale=np.sqrt(1.0 / hidden_nodes), size=(hidden_nodes, n_outputs))
    b2 = np.zeros(n_outputs, dtype=np.float64)

    loss_history = []

    for _ in range(epochs):
        h = np.tanh(X_scaled @ W1 + b1)
        y_hat = h @ W2 + b2

        mse = np.mean((y_hat - y_scaled) ** 2)
        l2_penalty = reg * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
        loss_history.append(float(mse + l2_penalty))

        d2 = 2.0 * (y_hat - y_scaled) / y_scaled.size
        d1 = (d2 @ W2.T) * (1.0 - h ** 2)

        W2 -= lr * (h.T @ d2 + 2.0 * reg * W2)
        b2 -= lr * d2.sum(axis=0)
        W1 -= lr * (X_scaled.T @ d1 + 2.0 * reg * W1)
        b1 -= lr * d1.sum(axis=0)

    y_final = np.tanh(X_scaled @ W1 + b1) @ W2 + b2
    ss_res = np.sum((y_scaled - y_final) ** 2, axis=0)
    ss_tot = np.sum((y_scaled - y_scaled.mean(axis=0)) ** 2, axis=0)
    r2_train = np.where(ss_tot == 0, 1.0, 1.0 - (ss_res / ss_tot))

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "hidden_nodes": hidden_nodes,
        "loss_history": loss_history,
        "r2_train": r2_train,
    }


def train_bbd_ensemble(
    X_scaled: np.ndarray,
    y_scaled: np.ndarray,
    n_models: int = 10,
    hidden_nodes: int | None = None,
    lr: float = 0.08,
    epochs: int = 4000,
    reg: float = 0.002,
    base_seed: int = 42,
) -> dict:
    """
    Trains an ensemble of small tanh neural networks with distinct initializations
    to stabilize predictions across BBD boundary corners.
    """
    members = [
        train_bbd_ann(
            X_scaled,
            y_scaled,
            hidden_nodes=hidden_nodes,
            lr=lr,
            epochs=epochs,
            reg=reg,
            seed=base_seed + i,
        )
        for i in range(n_models)
    ]

    y_final = predict_scaled(X_scaled, {"members": members})
    ss_res = np.sum((y_scaled - y_final) ** 2, axis=0)
    ss_tot = np.sum((y_scaled - y_scaled.mean(axis=0)) ** 2, axis=0)
    r2_train = np.where(ss_tot == 0, 1.0, 1.0 - (ss_res / ss_tot))

    return {
        "members": members,
        "hidden_nodes": members[0]["hidden_nodes"],
        "r2_train": r2_train,
    }


# ==============================================================================
# STEP 4: LEAVE-ONE-OUT CROSS-VALIDATION (LOOCV)
# ==============================================================================
def evaluate_loocv(
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    n_models: int = 10,
    hidden_nodes: int | None = None,
    lr: float = 0.08,
    epochs: int = 4000,
    reg: float = 0.002,
    base_seed: int = 42,
) -> dict:
    """
    Performs leakage-free Leave-One-Out Cross-Validation in real lab units.
    """
    n_runs = X_raw.shape[0]
    oof_preds_real = np.zeros_like(y_raw, dtype=np.float64)

    for i in range(n_runs):
        X_train_raw = np.delete(X_raw, i, axis=0)
        y_train_raw = np.delete(y_raw, i, axis=0)
        X_val_raw = X_raw[[i], :]

        X_tr_sc, y_tr_sc, fold_scaler = scale_experiment_data(X_train_raw, y_train_raw)
        X_val_sc = 2.0 * (X_val_raw - fold_scaler["X_min"]) / fold_scaler["X_span"] - 1.0

        fold_model = train_bbd_ensemble(
            X_tr_sc,
            y_tr_sc,
            n_models=n_models,
            hidden_nodes=hidden_nodes,
            lr=lr,
            epochs=epochs,
            reg=reg,
            base_seed=base_seed,
        )
        y_val_sc = predict_scaled(X_val_sc, fold_model)
        _, y_val_real = unscale_predictions(X_val_sc, y_val_sc, fold_scaler)
        oof_preds_real[i] = y_val_real[0]

    ss_res = np.sum((y_raw - oof_preds_real) ** 2, axis=0)
    ss_tot = np.sum((y_raw - y_raw.mean(axis=0)) ** 2, axis=0)
    r2_loocv = np.where(ss_tot == 0, 1.0, 1.0 - (ss_res / ss_tot))
    rmse_loocv = np.sqrt(np.mean((y_raw - oof_preds_real) ** 2, axis=0))

    return {
        "oof_preds_real": oof_preds_real,
        "r2_loocv": r2_loocv,
        "rmse_loocv": rmse_loocv,
    }


# ==============================================================================
# STEP 5: VIRTUAL GRID SEARCH & DERRINGER-SUICH DESIRABILITY OPTIMIZATION
# ==============================================================================
def optimize_operating_conditions(
    model: dict,
    scaler: dict,
    factor_cols: list[str],
    response_cols: list[str],
    goals: list[str],
    grid_steps: int | None = None,
) -> dict:
    """
    Searches the continuous [-1, 1]^k parameter space, ranks combinations via
    Derringer-Suich desirability, and returns optimal real-world settings.
    """
    n_inputs = len(factor_cols)
    n_outputs = len(response_cols)

    if len(goals) != n_outputs:
        raise ValueError(
            f"Length of goals ({len(goals)}) must match response_cols ({n_outputs})."
        )

    if grid_steps is None:
        if n_inputs <= 2:
            grid_steps = 80
        elif n_inputs == 3:
            grid_steps = 35
        elif n_inputs == 4:
            grid_steps = 20
        else:
            grid_steps = 12

    axes = [np.linspace(-1.0, 1.0, grid_steps) for _ in range(n_inputs)]
    mesh = np.meshgrid(*axes, indexing="ij")
    virtual_X_sc = np.column_stack([m.ravel() for m in mesh])

    preds_sc = predict_scaled(virtual_X_sc, model)

    # 5% headroom prevents flat saturation when predictions slightly exceed y_max
    individual_d = []
    for i, goal in enumerate(goals):
        g = goal.strip().lower()
        if g == "max":
            individual_d.append(np.clip(preds_sc[:, i] / 1.05, 0.0, 1.0))
        elif g == "min":
            individual_d.append(np.clip((1.05 - preds_sc[:, i]) / 1.05, 0.0, 1.0))
        else:
            raise ValueError(f"Unsupported goal '{goal}'. Use 'max' or 'min'.")

    overall_d = np.prod(individual_d, axis=0) ** (1.0 / n_outputs)
    best_idx = int(np.argmax(overall_d))

    best_X_sc = virtual_X_sc[[best_idx]]
    best_y_sc = preds_sc[[best_idx]]
    best_X_real, best_y_real = unscale_predictions(best_X_sc, best_y_sc, scaler)

    return {
        "best_params": dict(zip(factor_cols, best_X_real[0])),
        "best_coded": dict(zip(factor_cols, best_X_sc[0])),
        "predicted_responses": dict(zip(response_cols, best_y_real[0])),
        "desirability": float(overall_d[best_idx]),
        "n_combinations_searched": len(virtual_X_sc),
    }


# ==============================================================================
# STEP 6A: SAVE / LOAD PORTABLE MODEL BUNDLE & INFERENCE HELPER
# ==============================================================================
def save_model_bundle(
    save_path: str,
    model: dict,
    scaler: dict,
    metadata: dict,
) -> None:
    """
    Saves trained ensemble weights, min-max scaler bounds, and column names
    into a self-contained .npz archive for reuse without retraining.
    """
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    members = model["members"] if "members" in model else [model]
    np.savez(
        out,
        W1_all=np.stack([m["W1"] for m in members]),
        b1_all=np.stack([m["b1"] for m in members]),
        W2_all=np.stack([m["W2"] for m in members]),
        b2_all=np.stack([m["b2"] for m in members]),
        X_min=scaler["X_min"],
        X_span=scaler["X_span"],
        y_min=scaler["y_min"],
        y_span=scaler["y_span"],
        factor_cols=np.array(metadata["factor_cols"], dtype=str),
        response_cols=np.array(metadata["response_cols"], dtype=str),
    )


def load_model_bundle(bundle_path: str) -> tuple[dict, dict, dict]:
    """
    Loads a saved .npz model bundle and reconstructs model, scaler, and metadata.
    """
    data = np.load(bundle_path, allow_pickle=False)
    members = [
        {
            "W1": data["W1_all"][i],
            "b1": data["b1_all"][i],
            "W2": data["W2_all"][i],
            "b2": data["b2_all"][i],
        }
        for i in range(len(data["W1_all"]))
    ]
    model = {"members": members, "hidden_nodes": members[0]["W1"].shape[1]}
    scaler = {
        "X_min": data["X_min"],
        "X_span": data["X_span"],
        "y_min": data["y_min"],
        "y_span": data["y_span"],
    }
    metadata = {
        "factor_cols": data["factor_cols"].tolist(),
        "response_cols": data["response_cols"].tolist(),
        "n_inputs": len(data["factor_cols"]),
        "n_outputs": len(data["response_cols"]),
    }
    return model, scaler, metadata


def predict_new_conditions(
    new_conditions: list[list[float]] | np.ndarray,
    model: dict,
    scaler: dict,
) -> np.ndarray:
    """
    Predicts real-world responses for arbitrary new experimental conditions.
    """
    X_new_real = np.atleast_2d(np.asarray(new_conditions, dtype=np.float64))
    X_new_sc = 2.0 * (X_new_real - scaler["X_min"]) / scaler["X_span"] - 1.0
    y_pred_sc = predict_scaled(X_new_sc, model)
    _, y_pred_real = unscale_predictions(X_new_sc, y_pred_sc, scaler)
    return y_pred_real


# ==============================================================================
# STEP 6B: 2D RESPONSE SURFACE CONTOUR VISUALIZER
# ==============================================================================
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


# ==============================================================================
# END-TO-END EXECUTION PIPELINE
# ==============================================================================
if __name__ == "__main__":
    # Resolves automatically to d:\GitHub\bbd-ann-reaction-optimizer regardless of where you run from
    REPO_ROOT = Path(__file__).resolve().parent.parent

    DATA_FILE = str(REPO_ROOT / "data" / "BBD_Realwork.csv")
    CLEAN_CSV = str(REPO_ROOT / "data" / "BBD_Realwork_clean.csv")
    MODEL_OUT = str(REPO_ROOT / "models" / "eps_bbd_ensemble.npz")
    PLOT_OUT  = str(REPO_ROOT / "assets" / "response_surface.png")

    FACTORS = [
        "A: Carbon source (% w/v)",
        "B: Temperature (°C)",
        "C: Initial pH",
        "D: Time (h)",
    ]
    RESPONSES = ["E: Yield (g/L)"]
    GOALS = ["max"]

    # 1. Load & prepare matrices
    df_clean = load_experiment_data(DATA_FILE, save_clean_csv=CLEAN_CSV)
    X_raw, y_raw, meta = prepare_xy_matrices(df_clean, FACTORS, RESPONSES)
    X_scaled, y_scaled, scaler = scale_experiment_data(X_raw, y_raw)

    # 2. Train tuned 10-model ANN ensemble & evaluate LOOCV
    ensemble = train_bbd_ensemble(
        X_scaled, y_scaled, n_models=10, hidden_nodes=5, reg=0.002, epochs=4000
    )
    cv = evaluate_loocv(
        X_raw, y_raw, n_models=10, hidden_nodes=5, reg=0.002, epochs=4000
    )

    print("=== Model Validation Summary ===")
    for i, col in enumerate(RESPONSES):
        print(
            f"  {col}: Train R² = {ensemble['r2_train'][i]:.4f} | "
            f"LOOCV R² = {cv['r2_loocv'][i]:.4f} | "
            f"LOOCV RMSE = ±{cv['rmse_loocv'][i]:.4f}"
        )

    # 3. Search 4D parameter space for optimal operating conditions
    opt = optimize_operating_conditions(ensemble, scaler, FACTORS, RESPONSES, GOALS)

    print(f"\n=== Recommended Optimal Conditions ({opt['n_combinations_searched']:,} combos searched) ===")
    for col in FACTORS:
        print(f"  {col:28s}: {opt['best_params'][col]:7.3f}  (coded: {opt['best_coded'][col]:+.2f})")
    for col in RESPONSES:
        print(f"  Predicted {col:18s}: {opt['predicted_responses'][col]:7.3f}")
    print(f"  Overall Desirability        : {opt['desirability']:.3f}")

    # 4. Save portable model bundle & generate GitHub response surface figure
    save_model_bundle(MODEL_OUT, ensemble, scaler, meta)
    plot_response_surfaces(
        ensemble,
        scaler,
        opt,
        FACTORS,
        RESPONSES,
        response_idx=0,
        X_raw=X_raw,
        save_path=PLOT_OUT,
    )

    # 5. Demonstrate standalone inference from the saved bundle
    loaded_model, loaded_scaler, _ = load_model_bundle(MODEL_OUT)
    confirmation_preds = predict_new_conditions(
        [
            [6.0, 30.0, 7.0, 48.0],    # Center point baseline
            [6.32, 29.74, 6.84, 67.0], # Predicted optimum confirmation test
        ],
        loaded_model,
        loaded_scaler,
    )
    print("\n=== Confirmation Run Predictions (Loaded from .npz) ===")
    print(f"  Center Point (48 h)       -> {confirmation_preds[0, 0]:.3f} g/L")
    print(f"  Predicted Optimum (67 h)  -> {confirmation_preds[1, 0]:.3f} g/L")