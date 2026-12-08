from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import streamlit as st

from src import (
    load_experiment_data,
    prepare_xy_matrices,
    scale_experiment_data,
    train_bbd_ensemble,
    evaluate_loocv,
    optimize_operating_conditions,
    predict_new_conditions,
    save_model_bundle,
    load_model_bundle,
    plot_response_surfaces,
    plot_training_loss,
    plot_loocv_parity,
)

# ==============================================================================
# PAGE CONFIGURATION & HEADER
# ==============================================================================
st.set_page_config(
    page_title="BBD-ANN Reaction Optimizer",
    page_icon="🧪",
    layout="wide",
)

st.title("🧪 BBD-ANN Reaction & Bioprocess Optimizer")
st.caption(
    "Train a pure-NumPy neural network ensemble on Box-Behnken / RSM data, "
    "or load a pre-trained `.npz` model bundle to simulate and optimize conditions instantly."
)

REPO_ROOT = Path(__file__).resolve().parent

# ==============================================================================
# STEP 1 & 2: SIDEBAR WORKFLOW MODE & CONFIGURATION
# ==============================================================================
st.sidebar.header("1. Choose Workflow Mode")
workflow_mode = st.sidebar.radio(
    "Mode",
    options=[
        "Train New Model (.csv / .xlsx)",
        "Load Saved Model (.npz)",
    ],
    label_visibility="collapsed",
)

# ------------------------------------------------------------------------------
# MODE A: TRAIN NEW MODEL FROM EXPERIMENTAL SPREADSHEET
# ------------------------------------------------------------------------------
if workflow_mode == "Train New Model (.csv / .xlsx)":
    st.sidebar.subheader("Upload Experimental Data")
    uploaded_file = st.sidebar.file_uploader(
        "Upload BBD / RSM file (.csv or .xlsx)",
        type=["csv", "xlsx", "xls"],
        help="Supports Design-Expert exports like '4 (?1)' and Windows/UTF-8 encodings.",
    )

    default_sample = REPO_ROOT / "data" / "BBD_Realwork_clean.csv"
    if not default_sample.exists():
        default_sample = REPO_ROOT / "data" / "BBD_Realwork.csv"

    use_sample = st.sidebar.checkbox(
        "Use built-in EPS fermentation dataset",
        value=(uploaded_file is None),
    )

    df_clean = None
    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        try:
            df_clean = load_experiment_data(tmp_path)
            st.sidebar.success(f"Loaded `{uploaded_file.name}` ({len(df_clean)} runs)")
        except Exception as e:
            st.sidebar.error(f"Could not parse file: {e}")
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    elif use_sample and default_sample.exists():
        df_clean = load_experiment_data(str(default_sample))
        st.sidebar.info(f"Using sample data: `{default_sample.name}` ({len(df_clean)} runs)")

    if df_clean is not None:
        with st.expander("Preview Sanitized Experimental Table", expanded=False):
            st.dataframe(df_clean, use_container_width=True)

        all_cols = df_clean.columns.tolist()
        st.sidebar.header("2. Configure Factors & Responses")

        factor_cols = st.sidebar.multiselect(
            "Input Factors (X)",
            options=all_cols,
            default=all_cols[:-1] if len(all_cols) > 1 else all_cols,
            help="Select the controlled experimental parameters (e.g., Temp, pH, Time).",
        )

        available_responses = [c for c in all_cols if c not in factor_cols]
        response_cols = st.sidebar.multiselect(
            "Measured Responses (y)",
            options=available_responses,
            default=[available_responses[-1]] if available_responses else [],
            help="Select one or more measured laboratory outcomes to optimize.",
        )

        goals = []
        if response_cols:
            st.sidebar.subheader("Optimization Goals")
            for resp in response_cols:
                choice = st.sidebar.radio(
                    f"Goal for `{resp}`",
                    options=["Maximize", "Minimize"],
                    index=0,
                    horizontal=True,
                    key=f"goal_train_{resp}",
                )
                goals.append("max" if choice == "Maximize" else "min")

        with st.sidebar.expander("3. Advanced ANN Hyperparameters", expanded=False):
            hidden_nodes = st.slider(
                "Hidden Layer Neurons",
                min_value=2,
                max_value=12,
                value=min(8, max(3, len(factor_cols) + 1)) if factor_cols else 5,
                help="Use 3–6 nodes for small 15–30 run BBD tables to prevent overfitting.",
            )
            n_models = st.slider(
                "Ensemble Size (Networks)",
                min_value=1,
                max_value=20,
                value=10,
                help="Averages multiple random initializations to stabilize edge predictions.",
            )
            reg = st.select_slider(
                "L2 Regularization (Weight Decay)",
                options=[0.0005, 0.001, 0.002, 0.004, 0.006, 0.01],
                value=0.002,
                help="Smooths the response surface across noisy replicates.",
            )
            epochs = st.slider(
                "Training Epochs",
                min_value=1000,
                max_value=8000,
                value=4000,
                step=500,
            )

        run_train_clicked = st.sidebar.button(
            "🚀 Train Model & Find Optimum",
            type="primary",
            use_container_width=True,
            disabled=(len(factor_cols) == 0 or len(response_cols) == 0),
        )

        if run_train_clicked:
            try:
                with st.spinner("Training ANN ensemble, running LOOCV, and searching parameter space..."):
                    X_raw, y_raw, meta = prepare_xy_matrices(df_clean, factor_cols, response_cols)
                    X_sc, y_sc, scaler = scale_experiment_data(X_raw, y_raw)

                    ensemble = train_bbd_ensemble(
                        X_sc,
                        y_sc,
                        n_models=n_models,
                        hidden_nodes=hidden_nodes,
                        reg=reg,
                        epochs=epochs,
                    )
                    cv = evaluate_loocv(
                        X_raw,
                        y_raw,
                        n_models=n_models,
                        hidden_nodes=hidden_nodes,
                        reg=reg,
                        epochs=epochs,
                    )
                    opt = optimize_operating_conditions(
                        ensemble,
                        scaler,
                        factor_cols,
                        response_cols,
                        goals,
                    )

                    st.session_state["opt_bundle"] = {
                        "source_mode": "trained",
                        "ensemble": ensemble,
                        "scaler": scaler,
                        "meta": meta,
                        "cv": cv,
                        "opt": opt,
                        "X_raw": X_raw,
                        "y_raw": y_raw,
                        "factor_cols": list(factor_cols),
                        "response_cols": list(response_cols),
                        "goals": list(goals),
                    }
            except Exception as e:
                st.error(f"Training failed: {e}")

    elif "opt_bundle" not in st.session_state:
        st.info("Upload a `.csv` or `.xlsx` experimental design table in the sidebar to begin.")

# ------------------------------------------------------------------------------
# MODE B: LOAD PRE-TRAINED .NPZ MODEL BUNDLE (NO EXCEL/CSV NEEDED)
# ------------------------------------------------------------------------------
else:
    st.sidebar.subheader("Upload Saved Model Bundle")
    uploaded_npz = st.sidebar.file_uploader(
        "Upload trained model (.npz)",
        type=["npz"],
        help="Upload a .npz archive exported by BBD-ANN Optimizer.",
    )

    default_npz = REPO_ROOT / "models" / "eps_bbd_ensemble.npz"
    use_sample_npz = False
    if uploaded_npz is None and default_npz.exists():
        use_sample_npz = st.sidebar.checkbox(
            "Use built-in EPS saved model (`eps_bbd_ensemble.npz`)",
            value=True,
        )

    loaded_model = None
    loaded_scaler = None
    loaded_meta = None

    if uploaded_npz is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".npz") as tmp:
            tmp.write(uploaded_npz.getbuffer())
            tmp_npz_path = tmp.name

        try:
            loaded_model, loaded_scaler, loaded_meta = load_model_bundle(tmp_npz_path)
            st.sidebar.success(
                f"Loaded `{uploaded_npz.name}` ({len(loaded_model['members'])} ensemble members)"
            )
        except Exception as e:
            st.sidebar.error(f"Invalid .npz model bundle: {e}")
        finally:
            Path(tmp_npz_path).unlink(missing_ok=True)

    elif use_sample_npz and default_npz.exists():
        loaded_model, loaded_scaler, loaded_meta = load_model_bundle(str(default_npz))
        st.sidebar.info(f"Using saved model: `{default_npz.name}`")

    if loaded_model is not None and loaded_meta is not None:
        npz_factors = loaded_meta["factor_cols"]
        npz_responses = loaded_meta["response_cols"]

        st.sidebar.header("2. Select Optimization Goals")
        npz_goals = []
        for resp in npz_responses:
            choice = st.sidebar.radio(
                f"Goal for `{resp}`",
                options=["Maximize", "Minimize"],
                index=0,
                horizontal=True,
                key=f"goal_npz_{resp}",
            )
            npz_goals.append("max" if choice == "Maximize" else "min")

        load_opt_clicked = st.sidebar.button(
            "⚡ Load Model & Find Optimum",
            type="primary",
            use_container_width=True,
        )

        if load_opt_clicked:
            try:
                with st.spinner("Searching parameter space using saved ensemble..."):
                    opt = optimize_operating_conditions(
                        loaded_model,
                        loaded_scaler,
                        npz_factors,
                        npz_responses,
                        npz_goals,
                    )
                    st.session_state["opt_bundle"] = {
                        "source_mode": "loaded_npz",
                        "ensemble": loaded_model,
                        "scaler": loaded_scaler,
                        "meta": loaded_meta,
                        "cv": None,
                        "opt": opt,
                        "X_raw": None,
                        "y_raw": None,
                        "factor_cols": list(npz_factors),
                        "response_cols": list(npz_responses),
                        "goals": list(npz_goals),
                    }
            except Exception as e:
                st.error(f"Optimization failed: {e}")

    elif "opt_bundle" not in st.session_state:
        st.info("Upload a `.npz` model bundle in the sidebar to run instant predictions and simulations.")


# ==============================================================================
# STEP 3, 4 & 5: RESULTS, SIMULATOR & VISUALIZATIONS (SHARED BY MODE A & MODE B)
# ==============================================================================
if "opt_bundle" in st.session_state:
    bundle = st.session_state["opt_bundle"]
    source_mode = bundle["source_mode"]
    ensemble = bundle["ensemble"]
    scaler = bundle["scaler"]
    cv = bundle["cv"]
    opt = bundle["opt"]
    b_factors = bundle["factor_cols"]
    b_responses = bundle["response_cols"]
    b_goals = bundle["goals"]
    y_raw_saved = bundle["y_raw"]

    st.divider()

    # --------------------------------------------------------------------------
    # STEP 3: VALIDATION METRICS & OPTIMUM SUMMARY TABLES
    # --------------------------------------------------------------------------
    if source_mode == "trained" and cv is not None:
        st.subheader("📊 Model Validation Summary (LOOCV)")
        for i, resp in enumerate(b_responses):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(f"{resp} — Train R²", f"{ensemble['r2_train'][i]:.4f}")
            c2.metric(f"{resp} — LOOCV R²", f"{cv['r2_loocv'][i]:.4f}")
            c3.metric(f"{resp} — LOOCV RMSE", f"±{cv['rmse_loocv'][i]:.4f}")
            c4.metric("Overall Desirability", f"{opt['desirability']:.3f}")
    else:
        st.subheader("📦 Loaded Pre-Trained Ensemble Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ensemble Members", f"{len(ensemble['members'])}")
        c2.metric("Input Factors", f"{len(b_factors)}")
        c3.metric("Target Responses", f"{len(b_responses)}")
        c4.metric("Overall Desirability", f"{opt['desirability']:.3f}")

    st.subheader(
        f"🎯 Recommended Optimal Conditions ({opt['n_combinations_searched']:,} combinations searched)"
    )

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Optimal Input Settings**")
        params_df = pd.DataFrame(
            [
                {
                    "Factor": col,
                    "Optimal Real Setting": round(opt["best_params"][col], 3),
                    "Coded Level [-1, +1]": f"{opt['best_coded'][col]:+.2f}",
                }
                for col in b_factors
            ]
        )
        st.dataframe(params_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("**Predicted Response at Optimum**")
        resp_rows = []
        for i, (resp, goal) in enumerate(zip(b_responses, b_goals)):
            row_dict = {
                "Response": resp,
                "Goal": "Maximize" if goal == "max" else "Minimize",
                "Predicted Optimum": round(opt["predicted_responses"][resp], 3),
            }
            if y_raw_saved is not None:
                best_obs = (
                    float(np.max(y_raw_saved[:, i]))
                    if goal == "max"
                    else float(np.min(y_raw_saved[:, i]))
                )
                row_dict["Best Observed in Data"] = round(best_obs, 3)
            resp_rows.append(row_dict)

        st.dataframe(pd.DataFrame(resp_rows), use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # STEP 4: INTERACTIVE "VIRTUAL BIOREACTOR" WHAT-IF SIMULATOR
    # --------------------------------------------------------------------------
    st.divider()
    st.subheader("🎛️ Virtual Bioreactor — Live What-If Simulator")
    st.caption(
        "Adjust any factor slider below to test custom operating conditions. "
        "Sliders initialize at the predicted optimum."
    )

    def reset_simulator_sliders():
        for idx, f_col in enumerate(b_factors):
            st.session_state[f"sim_slider_{idx}_{f_col}"] = float(opt["best_params"][f_col])

    st.button("↺ Reset Sliders to Predicted Optimum", on_click=reset_simulator_sliders)

    sim_cols = st.columns(min(2, len(b_factors)))
    sim_inputs = []

    for i, col in enumerate(b_factors):
        f_min = float(scaler["X_min"][i])
        f_max = float(scaler["X_min"][i] + scaler["X_span"][i])
        f_opt = float(np.clip(opt["best_params"][col], f_min, f_max))
        step_size = (f_max - f_min) / 100.0 if f_max > f_min else 0.01

        with sim_cols[i % len(sim_cols)]:
            val = st.slider(
                label=col,
                min_value=f_min,
                max_value=f_max,
                value=f_opt,
                step=step_size,
                key=f"sim_slider_{i}_{col}",
            )
            coded_val = (
                2.0 * (val - f_min) / (f_max - f_min) - 1.0 if f_max > f_min else 0.0
            )
            st.caption(f"Coded level: `{coded_val:+.2f}`")
            sim_inputs.append(val)

    sim_pred = predict_new_conditions([sim_inputs], ensemble, scaler)[0]

    st.markdown("**Simulated Response at Custom Settings**")
    metric_cols = st.columns(len(b_responses))
    for i, (resp, goal) in enumerate(zip(b_responses, b_goals)):
        pred_val = float(sim_pred[i])
        opt_val = float(opt["predicted_responses"][resp])
        delta_val = pred_val - opt_val

        metric_cols[i].metric(
            label=resp,
            value=f"{pred_val:.3f}",
            delta=f"{delta_val:+.3f} vs. Optimum",
            delta_color="normal" if goal == "max" else "inverse",
        )

    # --------------------------------------------------------------------------
    # STEP 5: DIAGNOSTIC PLOTS & ONE-CLICK DOWNLOADS
    # --------------------------------------------------------------------------
    st.divider()
    st.subheader("📈 Response Surface Visualizations & Export")

    if len(b_responses) > 1:
        selected_resp = st.selectbox(
            "Select response to visualize",
            options=b_responses,
            index=0,
        )
        resp_idx = b_responses.index(selected_resp)
    else:
        selected_resp = b_responses[0]
        resp_idx = 0

    has_parity = cv is not None and y_raw_saved is not None
    has_loss = any("loss_history" in m for m in ensemble["members"])

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        surface_file = tmp_path / "response_surface.png"
        model_file = tmp_path / "bbd_ann_ensemble.npz"

        plot_response_surfaces(
            model=ensemble,
            scaler=scaler,
            opt_result=opt,
            factor_cols=b_factors,
            response_cols=b_responses,
            response_idx=resp_idx,
            X_raw=bundle["X_raw"],
            save_path=str(surface_file),
        )
        surface_bytes = surface_file.read_bytes()

        save_model_bundle(
            save_path=str(model_file),
            model=ensemble,
            scaler=scaler,
            metadata=bundle["meta"],
        )
        model_bytes = model_file.read_bytes()

        if has_parity:
            parity_file = tmp_path / "loocv_parity.png"
            plot_loocv_parity(
                y_actual=y_raw_saved,
                oof_preds=cv["oof_preds_real"],
                response_cols=b_responses,
                r2_loocv=cv["r2_loocv"],
                rmse_loocv=cv["rmse_loocv"],
                response_idx=resp_idx,
                save_path=str(parity_file),
            )
            parity_bytes = parity_file.read_bytes()

        if has_loss:
            loss_file = tmp_path / "training_loss.png"
            plot_training_loss(model=ensemble, save_path=str(loss_file))
            loss_bytes = loss_file.read_bytes()

    tab_names = ["🗺️ Response Surfaces"]
    if has_parity:
        tab_names.append("🎯 LOOCV Parity Plot")
    if has_loss:
        tab_names.append("📉 Training Loss")

    tabs = st.tabs(tab_names)
    tab_idx = 0

    with tabs[tab_idx]:
        st.image(surface_bytes, use_container_width=True)
        st.download_button(
            label="⬇️ Download Response Surface Plot (.png)",
            data=surface_bytes,
            file_name="response_surface.png",
            mime="image/png",
        )
    tab_idx += 1

    if has_parity:
        with tabs[tab_idx]:
            st.image(parity_bytes, use_container_width=True)
            st.download_button(
                label="⬇️ Download LOOCV Parity Plot (.png)",
                data=parity_bytes,
                file_name="loocv_parity.png",
                mime="image/png",
            )
        tab_idx += 1

    if has_loss:
        with tabs[tab_idx]:
            st.image(loss_bytes, use_container_width=True)
            st.download_button(
                label="⬇️ Download Training Loss Curve (.png)",
                data=loss_bytes,
                file_name="training_loss.png",
                mime="image/png",
            )

    if source_mode == "trained":
        st.subheader("💾 Export Trained Model Bundle")
        st.caption(
            "Download the self-contained `.npz` archive (ensemble weights, min-max scaler bounds, "
            "and column metadata) to reload later in Mode B without retraining."
        )
        st.download_button(
            label="⬇️ Download Trained Ensemble (.npz)",
            data=model_bytes,
            file_name="bbd_ann_ensemble.npz",
            mime="application/octet-stream",
        )