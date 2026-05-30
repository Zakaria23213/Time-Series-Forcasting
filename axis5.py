"""
Axis 5: Forecasting & Uncertainty Quantification
=================================================
All statistical functions implemented from scratch.
References: Brockwell & Davis (B&D) §3.3, §5.4, §6.1, §9.4
            
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.stats import norm  # quantile lookup ONLY
import io


# ============================================================
# 1. PSI-WEIGHT RECURSION (from scratch — mandatory)
#    Already implemented in Axis 3; reproduced here for
#    standalone correctness and so Axis 5 has no Axis 3 import
#    dependency at runtime.
# ============================================================

def compute_psi_weights(
    phi: np.ndarray,
    theta: np.ndarray,
    h_max: int,
) -> np.ndarray:
    """
    Recursively compute ψ-weights of the MA(∞) representation (B&D §3.3, homework eq. 17).

    Recurrence:
        ψ_0 = 1
        ψ_j = θ_j + Σ_{k=1}^{min(p,j)} φ_k * ψ_{j-k},   j ≥ 1
    with θ_j = 0 for j > q.

    Returns array of shape (h_max + 1,): [ψ_0, ψ_1, ..., ψ_{h_max}].
    """
    p = len(phi)
    q = len(theta)
    psi = np.zeros(h_max + 1)
    psi[0] = 1.0

    for j in range(1, h_max + 1):
        theta_j = theta[j - 1] if j <= q else 0.0
        ar_sum  = sum(phi[k - 1] * psi[j - k] for k in range(1, min(p, j) + 1))
        psi[j]  = theta_j + ar_sum

    return psi


# ============================================================
# 2. PREDICTION ERROR VARIANCE (from scratch — mandatory)
# ============================================================

def prediction_error_variance(
    psi: np.ndarray,
    sigma2: float,
    h_max: int,
) -> np.ndarray:
    """
    h-step prediction error variance using ψ-weights (B&D §3.3, homework eq. 15).

    σ²(h) = σ² * Σ_{j=0}^{h-1} ψ_j²

    Returns array of shape (h_max,): [σ²(1), σ²(2), ..., σ²(h_max)].
    """
    sigma2_h = np.zeros(h_max)
    cumsum_psi2 = 0.0
    for h in range(1, h_max + 1):
        cumsum_psi2 += psi[h - 1] ** 2   # add ψ_{h-1}
        sigma2_h[h - 1] = sigma2 * cumsum_psi2
    return sigma2_h


# ============================================================
# 3. PREDICTION INTERVALS (from scratch)
# ============================================================

def prediction_intervals(
    point_forecasts: np.ndarray,
    sigma2_h: np.ndarray,
    levels: list[float] = [0.50, 0.80, 0.95],
) -> dict:
    """
    Gaussian prediction intervals at specified nominal coverage levels
    (B&D §3.3, homework eq. 16).

    PI(h, 1-α) = X̂_{n+h|n} ± z_{α/2} * σ(h)

    Parameters
    ----------
    point_forecasts : shape (h_max,), point forecasts on the stationary scale
    sigma2_h        : shape (h_max,), prediction error variances σ²(h)
    levels          : nominal coverage levels, e.g. [0.50, 0.80, 0.95]

    Returns dict: level -> {"lower": ndarray, "upper": ndarray}
    """
    sigma_h = np.sqrt(np.maximum(sigma2_h, 0.0))
    pi = {}
    for level in levels:
        alpha = 1.0 - level
        z = norm.ppf(1.0 - alpha / 2.0)   # z_{alpha/2}
        pi[level] = {
            "lower": point_forecasts - z * sigma_h,
            "upper": point_forecasts + z * sigma_h,
        }
    return pi


# ============================================================
# 4. H-STEP FORECASTS (from fitted model)
# ============================================================

def generate_forecasts(
    fitted_model,
    h_max: int,
) -> np.ndarray:
    """
    Generate h-step ahead point forecasts using the statsmodels fitted model.
    (MLE / Kalman smoother is allowed for the prediction step.)

    Returns array of shape (h_max,).
    """
    forecast_result = fitted_model.forecast(steps=h_max)
    return np.array(forecast_result)


# ============================================================
# 5. BACK-TRANSFORMATION (from scratch)
# ============================================================

def back_transform_forecasts(
    forecasts: np.ndarray,
    pi: dict,
    transformations: dict,
    x_original: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """
    Back-transform point forecasts and prediction intervals to the original scale.
    (B&D §6.1, homework §2.5.1)

    Steps applied in REVERSE order of Axis 1 transformations:
        1. Undo regular differencing (d times cumulative sum)
        2. Undo seasonal differencing (D times seasonal cumulative sum)
        3. Undo Box-Cox transformation

    Parameters
    ----------
    forecasts        : point forecasts on the stationary (transformed+differenced) scale
    pi               : prediction intervals dict from prediction_intervals()
    transformations  : dict from st.session_state["axis1"]["transformations"]
    x_original       : original (imputed, pre-difference) series from Axis 1

    Returns (bt_forecasts, bt_pi) on the original scale.
    """
    d   = transformations["diff_d"]
    D   = transformations["diff_D"]
    s   = transformations["diff_s"]
    lam = transformations["box_cox_lambda"]
    bc  = transformations["box_cox_applied"]
    init_vals = transformations["initial_values"]  # shape (d + D*s,)

    # We need the last values of the Box-Cox (or log) transformed series
    # to "integrate" (undo differencing). These are stored in init_vals
    # but we actually need the last d + D*s values of the post-BC series.
    # Strategy: recompute the post-BC series from x_original.

    if bc and lam is not None:
        if abs(lam) < 1e-10:
            x_bc = np.log(x_original)
        else:
            x_bc = (x_original ** lam - 1.0) / lam
    else:
        x_bc = x_original.copy()

    def _undo_boxcox(arr, lam_val):
        """Undo Box-Cox transformation."""
        if abs(lam_val) < 1e-10:
            return np.exp(arr)
        return np.maximum(lam_val * arr + 1.0, 1e-10) ** (1.0 / lam_val)

    def _back_transform_array(fc_arr):
        """
        Back-transform a forecast/bound array through the full chain.

        Correct order (reverse of Axis 1):
          1. Undo D seasonal differences (using x_bc as reference)
          2. Undo d regular differences  (using x_bc_after_seasonal as reference)
          3. Undo Box-Cox
        """
        h_max = len(fc_arr)
        result = fc_arr.copy()

        # ── Step 1: Undo D seasonal differences ─────────────
        # x_stat[t] = x_d1[t] - x_d1[t-s]  (one seasonal diff)
        # => x_d1[n+h] = x_stat[n+h] + x_d1[n+h-s]
        # For h=1..s, x_d1[n+h-s] = x_bc_d1[n+h-s] (known history)
        # For h>s, x_d1[n+h-s] = result[h-s-1] (previously computed)
        if D > 0 and s > 1:
            # Compute x_bc_d1: first regular difference of x_bc
            x_bc_d1 = x_bc[1:] - x_bc[:-1]  # length n_bc - 1
            # Apply D times
            x_ref = x_bc_d1.copy()
            for _ in range(D):
                undone = np.zeros(h_max)
                for h in range(h_max):
                    ref_idx = len(x_ref) - s + h  # index into history
                    if ref_idx >= 0 and h < s:
                        undone[h] = result[h] + x_ref[ref_idx]
                    elif h >= s:
                        undone[h] = result[h] + undone[h - s]
                    else:
                        undone[h] = result[h]
                result = undone
                # x_ref for next D iteration: append result to x_ref
                x_ref = np.concatenate([x_ref, result])

        # ── Step 2: Undo d regular differences ───────────────
        # x_d1[n+h] = x_bc[n+h] - x_bc[n+h-1]
        # => x_bc[n+h] = x_d1[n+h] + x_bc[n+h-1]
        if d > 0:
            for _ in range(d):
                integrated = np.zeros(h_max)
                integrated[0] = result[0] + x_bc[-1]
                for h in range(1, h_max):
                    integrated[h] = result[h] + integrated[h - 1]
                result = integrated

        # ── Step 3: Undo Box-Cox ─────────────────────────────
        if bc and lam is not None:
            result = _undo_boxcox(result, lam)

        return result

    # ── Back-transform point forecasts ──────────────────────
    fc_bt = _back_transform_array(forecasts.copy())

    # ── Back-transform prediction intervals ─────────────────
    # For log-differenced series, back-transforming the raw bounds through
    # the cumulative sum causes explosion because small additive differences
    # on the stationary scale become multiplicative after integration.
    # Correct approach (B&D §6.1): use multiplicative PI on original scale:
    #   PI_original = fc_bt * exp(± z * sigma_stationary(h))
    bt_pi = {}

    if bc and lam is not None and (d > 0 or D > 0):
        for level, bounds in pi.items():
            alpha = 1.0 - level
            z = norm.ppf(1.0 - alpha / 2.0)
            sigma_stat = (bounds["upper"] - bounds["lower"]) / (2.0 * z)
            if abs(lam) < 1e-10:
                # Log transform: multiplicative PI
                lo_bt = fc_bt * np.exp(-z * sigma_stat)
                hi_bt = fc_bt * np.exp(+z * sigma_stat)
            else:
                # Box-Cox with lambda != 0: delta method approximation
                lo_bt = fc_bt * np.exp(-z * sigma_stat)
                hi_bt = fc_bt * np.exp(+z * sigma_stat)
            bt_pi[level] = {
                "lower": np.maximum(lo_bt, 0.0),
                "upper": hi_bt,
            }
    else:
        for level, bounds in pi.items():
            lo_bt = _back_transform_array(bounds["lower"].copy())
            hi_bt = _back_transform_array(bounds["upper"].copy())
            bt_pi[level] = {
                "lower": np.minimum(lo_bt, hi_bt),
                "upper": np.maximum(lo_bt, hi_bt),
            }

    return fc_bt, bt_pi


# ============================================================
# 6. FORECAST TABLE
# ============================================================

def build_forecast_table(
    h_max: int,
    t_index,
    point_forecasts: np.ndarray,
    pi: dict,
    on_original_scale: bool,
) -> pd.DataFrame:
    """
    Build the exportable forecast table (homework §2.5.3).
    Columns: Step, Date/Time, Point Forecast, Lower/Upper 50/80/95 PI.
    """
    n_hist = len(t_index)
    try:
        # Extend datetime index
        freq = pd.infer_freq(pd.DatetimeIndex(t_index))
        future_index = pd.date_range(
            start=pd.DatetimeIndex(t_index)[-1],
            periods=h_max + 1,
            freq=freq,
        )[1:]
        date_col = [str(d)[:10] for d in future_index]
    except Exception:
        date_col = [f"t+{h}" for h in range(1, h_max + 1)]

    scale_note = " (original scale)" if on_original_scale else " (stationary scale)"
    rows = {
        "Step": np.arange(1, h_max + 1),
        "Date/Time": date_col,
        f"Point Forecast{scale_note}": np.round(point_forecasts, 4),
    }
    for level in [0.50, 0.80, 0.95]:
        pct = int(level * 100)
        if level in pi:
            rows[f"Lower {pct}% PI"] = np.round(pi[level]["lower"], 4)
            rows[f"Upper {pct}% PI"] = np.round(pi[level]["upper"], 4)

    return pd.DataFrame(rows)


# ============================================================
# 7. SPECTRAL INSIGHT TEXT (from model parameters)
# ============================================================

def spectral_insight_text(
    phi: np.ndarray,
    theta: np.ndarray,
    sigma2: float,
    d: int,
    D: int,
    s: int,
    psi: np.ndarray,
) -> str:
    """
    Generate the Spectral Insight Panel text (homework §2.5.4).
    Explains forecast behavior in terms of spectral properties.
    """
    p = len(phi)
    q = len(theta)

    lines = ["### 📡 Spectral Interpretation of Forecast Behavior"]
    lines.append("")

    # ARIMA with d >= 1
    if d >= 1:
        lines.append(
            f"**ARIMA with d={d} (unbounded spectrum at λ=0):**  "
            f"The spectral density f_X(λ) has a pole at λ=0, meaning the process has "
            f"infinite variance in the long-run. Forecasts follow a polynomial trend of "
            f"degree d−1 as h→∞. "
        )
        if d == 1:
            lines.append(
                "For d=1 (random walk component), the forecast function is **flat** — "
                "equal to the last projected value — and prediction intervals grow like "
                "**√h** (σ(h) = σ·√h for a pure random walk). This is visible as the "
                "fan widening at an increasing rate."
            )
        lines.append("")

    # Seasonal component
    if D >= 1 and s > 1:
        lam_s = 2 * np.pi / s
        lines.append(
            f"**SARIMA seasonal component (D={D}, s={s}):**  "
            f"The spectral density has a pole at the seasonal frequency λ_s = 2π/{s} "
            f"≈ {lam_s:.4f} rad/unit (period = {s} time units). "
            "The forecast function exhibits a **persistent quasi-periodic oscillation** "
            f"with period {s}. This is the mechanism by which the model extrapolates "
            "the seasonal pattern into the future."
        )
        lines.append("")

    # AR roots and spectral peaks
    if p >= 2:
        # Compute AR roots
        ar_poly = np.concatenate([[1], -phi])  # 1 - phi_1*z - ...
        roots = np.roots(ar_poly)
        moduli = np.abs(roots)
        largest_modulus = np.max(moduli)
        # Speed of mean reversion
        if largest_modulus < 1.0:
            n_half = -np.log(2) / np.log(largest_modulus) if largest_modulus > 0 else np.inf
            lines.append(
                f"**Stationary AR component (p={p}):**  "
                f"The largest AR root modulus is {largest_modulus:.4f} < 1 (causal). "
                f"Forecasts decay geometrically toward the process mean, halving "
                f"approximately every **{n_half:.1f} steps**. "
                "This corresponds to the spectral density being continuous and bounded."
            )
            # Check for complex roots (oscillatory behavior)
            complex_roots = roots[np.abs(roots.imag) > 1e-6]
            if len(complex_roots) > 0:
                dominant = complex_roots[np.argmax(np.abs(complex_roots))]
                freq_peak = abs(np.angle(dominant))
                period_peak = 2 * np.pi / freq_peak if freq_peak > 0 else np.inf
                lines.append(
                    f"The AR polynomial has complex roots near the unit circle, "
                    f"creating a **spectral peak at λ ≈ {freq_peak:.4f} rad/unit "
                    f"(period ≈ {period_peak:.1f})**. "
                    "The forecast function therefore exhibits a damped quasi-periodic "
                    "oscillation before decaying to the mean."
                )
        lines.append("")

    # Psi-weight decay
    h_show = min(20, len(psi) - 1)
    psi_decay_idx = next(
        (j for j in range(1, h_show + 1) if abs(psi[j]) < 0.05), h_show
    )
    lines.append(
        f"**ψ-weight decay:**  "
        f"The MA(∞) representation has ψ_0=1"
        + (f", ψ_1={psi[1]:.3f}" if len(psi) > 1 else "")
        + (f", ψ_2={psi[2]:.3f}" if len(psi) > 2 else "")
        + f", ... The weights become negligible (|ψ_j| < 0.05) "
        f"after j ≈ {psi_decay_idx} steps. "
        "This determines how far into the future the current observations "
        "meaningfully influence the forecast — beyond this horizon, the model "
        "essentially reverts to its unconditional mean (or trend for ARIMA)."
    )
    lines.append("")
    lines.append(
        "*Reference: The theoretical spectrum f_X(λ) plotted in Axis 2 directly "
        "encodes all of the above — AR poles appear as peaks, the differencing "
        "order controls the low-frequency behavior, and the ψ-weight decay rate "
        "determines the spectral bandwidth.*"
    )

    return "\n".join(lines)


# ============================================================
# 8. PLOTTING HELPERS
# ============================================================

def plot_fan_chart(
    t_index_hist,
    x_hist: np.ndarray,
    t_index_future,
    point_forecasts: np.ndarray,
    pi: dict,
    n_hist_display: int = 50,
    title: str = "Fan Chart — Forecasts with Prediction Intervals",
) -> go.Figure:
    """
    Fan chart with cascading nested prediction intervals (homework §2.5.2).
    Shows last n_hist_display observations for context.
    """
    # Trim historical display
    n_show = min(n_hist_display, len(x_hist))
    x_disp = x_hist[-n_show:]
    t_disp = t_index_hist[-n_show:] if hasattr(t_index_hist, '__len__') else t_index_hist[-n_show:]

    fig = go.Figure()

    # Fan bands — outer to inner (so inner renders on top)
    fan_config = [
        (0.95, "rgba(173,216,230,0.35)", "95% PI"),
        (0.80, "rgba(100,149,237,0.40)", "80% PI"),
        (0.50, "rgba(65, 105,225,0.45)", "50% PI"),
    ]
    for level, color, label in fan_config:
        if level not in pi:
            continue
        lo = pi[level]["lower"]
        hi = pi[level]["upper"]
        fig.add_trace(go.Scatter(
            x=list(t_index_future) + list(t_index_future)[::-1],
            y=list(hi) + list(lo)[::-1],
            fill="toself",
            fillcolor=color,
            line=dict(color="rgba(0,0,0,0)"),
            name=label,
            hoverinfo="skip",
        ))

    # Historical data
    fig.add_trace(go.Scatter(
        x=list(t_disp),
        y=x_disp,
        mode="lines",
        name="Historical",
        line=dict(color="#1f77b4", width=1.5),
    ))

    # Point forecasts
    fig.add_trace(go.Scatter(
        x=list(t_index_future),
        y=point_forecasts,
        mode="lines+markers",
        name="Point Forecast",
        line=dict(color="#d62728", width=2),
        marker=dict(size=5, color="#d62728"),
        hovertemplate="Step %{pointNumber+1}<br>Forecast: %{y:.4f}<extra></extra>",
    ))

    # Vertical line at forecast origin
    try:
        fig.add_vline(
            x=t_disp[-1] if hasattr(t_disp[-1], 'isoformat') else float(t_disp[-1]),
            line_dash="dash", line_color="gray", line_width=1,
            annotation_text="Forecast origin",
        )
    except Exception:
        pass

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Value",
        template="plotly_white",
        height=480,
        legend=dict(orientation="h", y=-0.2),
        hovermode="x unified",
    )
    return fig


# ============================================================
# 9. STREAMLIT PAGE
# ============================================================

def render_axis5():
    st.title("🔮 Axis 5 — Forecasting & Uncertainty Quantification")
    st.caption("B&D §3.3, §5.4, §6.1 | STAT720 §7")

    # ── Guards ─────────────────────────────────────────────
    if "axis4" not in st.session_state:
        st.error("⚠️ Complete Axis 4 (model validation) before forecasting.")
        return
    if not st.session_state["axis4"].get("model_is_adequate", False):
        st.error(
            "❌ The fitted model failed Axis 4 validation. "
            "Return to Axis 3, select a different model, and re-validate."
        )
        return

    a1 = st.session_state["axis1"]
    a3 = st.session_state["axis3"]

    phi    = a3["params"]["phi"]
    theta  = a3["params"]["theta"]
    sigma2 = a3["params"]["sigma2"]
    fitted = a3["fitted_model"]
    psi_50 = a3["psi_weights"]   # precomputed up to lag 50 in Axis 3

    d = a1["transformations"]["diff_d"]
    D = a1["transformations"]["diff_D"]
    s = a1["transformations"]["diff_s"] or 0
    bc_applied = a1["transformations"]["box_cox_applied"]

    model_str = (
        f"ARIMA({a3['model_order']['p']},{a3['model_order']['d']},{a3['model_order']['q']})"
        + (f"×({a3['model_order']['P']},{a3['model_order']['D']},{a3['model_order']['Q']}){s}"
           if s > 0 else "")
    )

    st.success(f"✅ Validated model: **{model_str}**. Ready to forecast.")
    if bc_applied:
        st.info("Box-Cox transformation was applied in Axis 1 — forecasts will be back-transformed to the original scale.")

    # ══════════════════════════════════════════════════════
    # SECTION A — Forecast Engine
    # ══════════════════════════════════════════════════════
    st.header("A · Forecast Engine")

    col1, col2 = st.columns([1, 2])
    with col1:
        h_max = st.number_input(
            "Forecast horizon h", min_value=1, max_value=60, value=12, step=1
        )
    with col2:
        n_hist_display = st.slider(
            "Historical observations to display", 20, min(200, a1["n"]), 50
        )

    if st.button("▶ Generate Forecast", type="primary"):
        with st.spinner("Computing forecasts and prediction intervals..."):

            # 1. Psi-weights (from scratch — mandatory)
            psi = compute_psi_weights(phi, theta, h_max=int(h_max))

            # 2. Prediction error variance σ²(h) (from scratch — mandatory)
            sigma2_h = prediction_error_variance(psi, sigma2, h_max=int(h_max))

            # 3. Point forecasts (statsmodels allowed for Kalman smoother)
            fc_stationary = generate_forecasts(fitted, h_max=int(h_max))

            # 4. Prediction intervals on stationary scale
            pi_stationary = prediction_intervals(
                fc_stationary, sigma2_h, levels=[0.50, 0.80, 0.95]
            )

            # 5. Back-transformation to original scale
            on_original = (d > 0 or D > 0 or bc_applied)
            if on_original:
                fc_display, pi_display = back_transform_forecasts(
                    fc_stationary,
                    pi_stationary,
                    a1["transformations"],
                    a1["x_original"],
                )
            else:
                fc_display  = fc_stationary
                pi_display  = pi_stationary

            # 6. Build future time index
            t_index = a1["t_index"]
            try:
                future_idx = pd.date_range(
                    start=pd.DatetimeIndex(t_index)[-1],
                    periods=int(h_max) + 1,
                    freq=pd.infer_freq(pd.DatetimeIndex(t_index)),
                )[1:]
            except Exception:
                future_idx = np.arange(len(t_index), len(t_index) + int(h_max))

        st.session_state["axis5"] = {
            "horizon":          int(h_max),
            "forecast_index":   np.array(future_idx),
            "point_forecast":   fc_display,
            "pi":               pi_display,
            "psi_weights":      psi,
            "pred_error_var":   sigma2_h,
            "on_original_scale": on_original,
            "fc_stationary":    fc_stationary,
            "pi_stationary":    pi_stationary,
        }
        st.success(f"✅ {int(h_max)}-step forecasts generated.")

    if "axis5" not in st.session_state:
        return

    a5 = st.session_state["axis5"]

    # ══════════════════════════════════════════════════════
    # SECTION B — Fan Chart
    # ══════════════════════════════════════════════════════
    st.header("B · Fan Chart")

    # Use original series for historical display if back-transformed
    x_hist = a1["x_original"] if a5["on_original_scale"] else a1["x_stationary"]
    t_hist = a1["t_index"]

    scale_label = "original scale" if a5["on_original_scale"] else "stationary scale"

    fig_fan = plot_fan_chart(
        t_index_hist    = t_hist,
        x_hist          = x_hist,
        t_index_future  = a5["forecast_index"],
        point_forecasts = a5["point_forecast"],
        pi              = a5["pi"],
        n_hist_display  = n_hist_display,
        title           = f"Fan Chart ({scale_label}) — {model_str}",
    )
    st.plotly_chart(fig_fan, use_container_width=True)

    # ── σ(h) growth plot ───────────────────────────────
    with st.expander("📐 Prediction Error Std Dev σ(h) by Horizon"):
        sigma_h = np.sqrt(a5["pred_error_var"])
        fig_sig = go.Figure()
        fig_sig.add_trace(go.Scatter(
            x=np.arange(1, a5["horizon"] + 1),
            y=sigma_h,
            mode="lines+markers",
            line=dict(color="#2ca02c", width=2),
            name="σ(h)",
        ))
        fig_sig.update_layout(
            title="Prediction Std Dev σ(h) vs Horizon h",
            xaxis_title="h", yaxis_title="σ(h)",
            template="plotly_white", height=280,
        )
        st.plotly_chart(fig_sig, use_container_width=True)

        st.latex(
            r"\sigma^2(h) = \sigma^2 \sum_{j=0}^{h-1} \psi_j^2"
            r"\qquad \psi_0=1,\quad \psi_j = \theta_j + \sum_{k=1}^{\min(p,j)} \phi_k \psi_{j-k}"
        )

    # ── Psi-weights table ──────────────────────────────
    with st.expander("🔢 ψ-Weights (MA∞ representation)"):
        psi = a5["psi_weights"]
        psi_df = pd.DataFrame({
            "j":   np.arange(len(psi)),
            "ψⱼ":  np.round(psi, 6),
            "ψⱼ²": np.round(psi ** 2, 6),
            "Σψⱼ² (cumulative)": np.round(np.cumsum(psi**2), 6),
        })
        st.dataframe(psi_df, use_container_width=True)

    # ══════════════════════════════════════════════════════
    # SECTION C — Forecast Table
    # ══════════════════════════════════════════════════════
    st.header("C · Forecast Table")

    df_table = build_forecast_table(
        h_max           = a5["horizon"],
        t_index         = t_hist,
        point_forecasts = a5["point_forecast"],
        pi              = a5["pi"],
        on_original_scale = a5["on_original_scale"],
    )
    st.dataframe(df_table, use_container_width=True)

    # CSV download
    csv_buffer = io.StringIO()
    df_table.to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️ Download Forecast Table (CSV)",
        data=csv_buffer.getvalue(),
        file_name=f"forecast_{model_str.replace('×','x')}.csv",
        mime="text/csv",
    )

    # ══════════════════════════════════════════════════════
    # SECTION D — Spectral Insight Panel
    # ══════════════════════════════════════════════════════
    st.header("D · Spectral Insight Panel")
    st.caption("Why do these forecasts look the way they do? — A Spectral Interpretation")

    insight = spectral_insight_text(
        phi    = phi,
        theta  = theta,
        sigma2 = sigma2,
        d      = d,
        D      = D,
        s      = int(s) if s else 0,
        psi    = psi,
    )
    with st.expander("📡 Open Spectral Interpretation", expanded=True):
        st.markdown(insight)

    # ══════════════════════════════════════════════════════
    # SECTION E — Export to session state (interface contract)
    # ══════════════════════════════════════════════════════
    st.divider()
    if st.button("✅ Confirm & Save Forecasts"):
        # Already saved on generation; just confirm
        st.session_state["axis5"]["confirmed"] = True
        st.success("✅ Axis 5 complete. Full Box-Jenkins pipeline finished.")
        st.balloons()


# ============================================================
# 10. ENTRY POINT
# ============================================================
if __name__ == "__main__":
    render_axis5()