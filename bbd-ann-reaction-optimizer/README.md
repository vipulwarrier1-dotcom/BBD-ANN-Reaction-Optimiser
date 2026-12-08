# BBD-ANN Reaction & Bioprocess Optimizer
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)]([https://your-app-url.streamlit.app](https://bbd-ann-reaction-optimiser-ombyiv2vcqenvtozvha6cf.streamlit.app/))

A lightweight, pure-NumPy **Artificial Neural Network (ANN) ensemble** paired with **Box-Behnken Design (BBD)** and **Derringer–Suich desirability optimization** to model non-linear experimental response surfaces and predict optimal operating conditions—built without heavy deep-learning frameworks.

![ANN Response Surface Slices](assets/response_surface.png)

---

## Why ANN Ensemble + BBD?

Traditional Response Surface Methodology (RSM) fits a global second-order polynomial equation to BBD experiments. While effective for gentle quadratic curvature, polynomial models often underfit sharp biological thresholds and multi-factor interactions in fermentation and chemical synthesis.

This pipeline solves small-sample experimental modeling by combining:
* **Pure-NumPy `tanh` Neural Networks:** Explicit forward/backward propagation with Xavier weight initialization and L2 weight decay to prevent overfitting on 15–46 run experimental designs.
* **Multi-Seed Ensemble Averaging:** Trains a committee of 10 independently initialized networks to eliminate boundary-corner extrapolation variance.
* **Leakage-Free Leave-One-Out Cross-Validation (LOOCV):** Fits min-max scalers strictly inside each training fold to report unbiased out-of-sample $R^2$ and RMSE in original laboratory units.
* **Multi-Response Desirability Optimization:** Searches the continuous $k$-dimensional factor space (`[-1, +1]^k`) and ranks combinations via geometric Derringer–Suich desirability for simultaneous `"max"` and `"min"` objectives.

---

## Case Study: Exopolysaccharide (EPS) Fermentation Optimization

Evaluated on a **4-factor, 29-run Box-Behnken Design** (24 factorial edge runs + 5 center-point replicates):
* **Factors:** Carbon source (`4–8 % w/v`), Temperature (`25–35 °C`), Initial pH (`6.0–8.0`), Time (`24–72 h`)
* **Response:** Exopolysaccharide Yield (`g/L`)

### Model Validation Benchmark
| Model | Training $R^2$ | LOOCV $R^2$ | LOOCV RMSE (`g/L`) |
| :--- | :---: | :---: | :---: |
| Classic 2nd-Order Quadratic RSM | — | `-0.1034` | `±0.6879` |
| **10-Model Pure-NumPy ANN Ensemble (`5` hidden nodes, `reg=0.002`)** | **`0.9573`** | **`0.1069`** | **`±0.6189`** |

*(Center-point biological replicate baseline across Runs 25–29: `7.896 ± 0.088 g/L`.)*

### Predicted Optimal Operating Conditions
| Parameter | Coded Level | Optimal Real Setting |
| :--- | :---: | :---: |
| **A: Carbon source (`% w/v`)** | `+0.16` | **`6.316 % w/v`** |
| **B: Temperature (`°C`)** | `-0.05` | **`29.737 °C`** |
| **C: Initial pH** | `-0.16` | **`6.842`** |
| **D: Time (`h`)** | `+0.79` | **`66.947 h`** |
| **Predicted EPS Yield (`g/L`)** | — | **`8.015 g/L`** |

---

## Repository Structure

```text
bbd-ann-reaction-optimizer/
├── assets/
│   └── response_surface.png       # 2D pairwise contour slices with optimal star markers
├── data/
│   └── BBD_Realwork.csv           # Experimental BBD dataset
├── models/
│   └── eps_bbd_ensemble.npz       # Saved ensemble weights + min-max scaler bounds
├── src/
│   ├── __init__.py                # Package exports
│   ├── optimizer.py               # Data sanitizer, ANN trainer, LOOCV, and grid optimizer
│   └── visualize.py               # Contour surface, training loss, and parity plotters
├── .gitignore
├── requirements.txt
└── README.md
