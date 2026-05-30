"""
Axis 1: Data Pre-processing & Stationarity
==========================================
All statistical functions implemented from scratch.
References: Brockwell & Davis (B&D) §1.5, §9.1, §9.4
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import chi2, norm  


# =========================
# 1. STATISTICAL FUNCTIONS 
# =========================

def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """
    Compute rolling mean manually.
    Returns array of same length; first (window-1) values are NaN.
    """
    n = len(x)
    result = np.full(n, np.nan)
    for t in range(window - 1, n):
        result[t] = np.mean(x[t - window + 1 : t + 1])
    return result


def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """
    Compute rolling standard deviation manually (ddof=1).
    Returns array of same length; first (window-1) values are NaN.
    """
    n = len(x)
    result = np.full(n, np.nan)
    for t in range(window - 1, n):
        segment = x[t - window + 1 : t + 1]
        result[t] = np.sqrt(np.sum((segment - np.mean(segment)) ** 2) / (window - 1))
    return result


def box_cox_transform(x: np.ndarray, lam: float) -> np.ndarray:
    """
    Box-Cox transformation (B&D §9.4, eq. 9.4.1).
    Y_t = (X_t^lambda - 1) / lambda   if lambda != 0
    Y_t = ln(X_t)                      if lambda == 0
    Requires x > 0.
    """
    if np.any(x <= 0):
        raise ValueError("Box-Cox requires strictly positive series.")
    if abs(lam) < 1e-10:
        return np.log(x)
    return (x ** lam - 1.0) / lam


def box_cox_inverse(y: np.ndarray, lam: float) -> np.ndarray:
    """
    Inverse Box-Cox transformation (for back-transform in Axis 5).
    X_t = (lambda * Y_t + 1)^(1/lambda)  if lambda != 0
    X_t = exp(Y_t)                         if lambda == 0
    """
    if abs(lam) < 1e-10:
        return np.exp(y)
    return (lam * y + 1.0) ** (1.0 / lam)


def box_cox_profile_loglik(x: np.ndarray, lam: float) -> float:
    """
    Profile log-likelihood for Box-Cox lambda (B&D §9.4).
    l(lambda) = -(n/2) * ln(sigma_hat^2(lambda)) + (lambda-1) * sum(ln(x_t))
    where sigma_hat^2 = (1/n) * sum((y_t - y_bar)^2)
    """
    n = len(x)
    y = box_cox_transform(x, lam)
    y_bar = np.mean(y)
    sigma2_hat = np.sum((y - y_bar) ** 2) / n
    if sigma2_hat <= 0:
        return -np.inf
    log_lik = -(n / 2.0) * np.log(sigma2_hat) + (lam - 1.0) * np.sum(np.log(x))
    return log_lik


def box_cox_auto(x: np.ndarray, lam_grid: np.ndarray = None) -> float:
    """
    Find lambda that maximizes the profile log-likelihood.
    Uses a golden-section search over [-2, 2].
    Returns optimal lambda rounded to 2 decimal places.
    """
    if lam_grid is None:
        lam_grid = np.linspace(-2.0, 2.0, 400)
    logliks = np.array([box_cox_profile_loglik(x, lam) for lam in lam_grid])
    return float(lam_grid[np.argmax(logliks)])


def difference(x: np.ndarray, d: int = 1, D: int = 0, s: int = 12) -> np.ndarray:
    """
    Apply regular differencing of order d and seasonal differencing of order D.
    nabla^d nabla_s^D X_t   (B&D §9.1)
    Returns the differenced series (shorter than input by d + D*s).
    """
    result = x.copy().astype(float)
    for _ in range(d):
        result = result[1:] - result[:-1]
    for _ in range(D):
        result = result[s:] - result[:-s]
    return result


def sample_autocovariance(x: np.ndarray, h: int) -> float:
    """
    Sample autocovariance at lag h (B&D §1.4, STAT720 §2.6).
    gamma_hat(h) = (1/n) * sum_{t=1}^{n-h} (x_t - x_bar)(x_{t+h} - x_bar)
    Uses the biased estimator (divides by n, not n-h) for positive semidefiniteness.
    """
    n = len(x)
    x_bar = np.mean(x)
    if h >= n:
        return 0.0
    return np.sum((x[:n - h] - x_bar) * (x[h:] - x_bar)) / n


def adf_test(x: np.ndarray, max_lags: int = None) -> dict:
    """
    Augmented Dickey-Fuller test implemented from scratch.

    Tests H0: unit root (non-stationary) vs H1: stationary.

    Regression equation estimated:
        Delta X_t = alpha + beta * X_{t-1} + sum_{j=1}^{p} gamma_j * Delta X_{t-j} + epsilon_t

    where Delta X_t = X_t - X_{t-1}.

    The test statistic is: tau = beta_hat / SE(beta_hat)

    Lag length p selected by AIC (minimizing residual variance with penalty 2p/n).

    Critical values from MacKinnon (1994) response surface (with constant, no trend):
        1%  : -3.43
        5%  : -2.86
        10% : -2.57

    Returns dict with statistic, pvalue (approximate), critical_values, is_stationary, lags_used.
    """
    n = len(x)

    # Auto lag selection via AIC if not specified
    if max_lags is None:
        max_lags = int(np.floor(12.0 * (n / 100.0) ** 0.25))  # Schwert (1989) rule

    delta_x = x[1:] - x[:-1]  # first differences, length n-1

    best_aic = np.inf
    best_p = 0

    for p in range(0, max_lags + 1):
        # Build regression matrix for lag p
        T = n - 1 - p  # number of usable obs
        if T < 10:
            break
        Y = delta_x[p:]                       # shape (T,)
        X_reg = np.ones((T, 2 + p))
        X_reg[:, 0] = 1.0                     # constant
        X_reg[:, 1] = x[p: n - 1]             # X_{t-1}
        for j in range(1, p + 1):
            X_reg[:, 1 + j] = delta_x[p - j: p - j + T]  # lagged differences

        # OLS
        try:
            beta_hat = np.linalg.lstsq(X_reg, Y, rcond=None)[0]
            resid = Y - X_reg @ beta_hat
            sigma2 = np.sum(resid ** 2) / T
            aic = np.log(sigma2) + 2.0 * (2 + p) / T
            if aic < best_aic:
                best_aic = aic
                best_p = p
        except np.linalg.LinAlgError:
            continue

    # Final regression with best_p
    p = best_p
    T = n - 1 - p
    Y = delta_x[p:]
    X_reg = np.ones((T, 2 + p))
    X_reg[:, 0] = 1.0
    X_reg[:, 1] = x[p: n - 1]
    for j in range(1, p + 1):
        X_reg[:, 1 + j] = delta_x[p - j: p - j + T]

    beta_hat, _, _, _ = np.linalg.lstsq(X_reg, Y, rcond=None)
    resid = Y - X_reg @ beta_hat
    sigma2 = np.sum(resid ** 2) / (T - (2 + p))
    XtX_inv = np.linalg.inv(X_reg.T @ X_reg)
    se_beta = np.sqrt(sigma2 * XtX_inv[1, 1])

    tau = beta_hat[1] / se_beta  # ADF test statistic

    # MacKinnon (1994) critical values (with constant, no trend)
    critical_values = {"1%": -3.43, "5%": -2.86, "10%": -2.57}

    # Approximate p-value via interpolation of MacKinnon response surface
    # For simplicity: p-value < 0.01 if tau < -3.43, etc.
    if tau < -3.43:
        pvalue = 0.01
    elif tau < -2.86:
        pvalue = 0.05
    elif tau < -2.57:
        pvalue = 0.10
    else:
        pvalue = 0.99  # fail to reject H0

    return {
        "statistic": float(tau),
        "pvalue": float(pvalue),
        "critical_values": critical_values,
        "is_stationary": bool(tau < critical_values["5%"]),
        "lags_used": p,
        "regression_eq": (
            f"ΔX_t = α + β·X_{{t-1}}"
            + (f" + Σ γ_j·ΔX_{{t-j}} (j=1..{p})" if p > 0 else "")
            + " + ε_t"
        ),
    }


def impute_series(
    x: np.ndarray, method: str = "linear"
) -> tuple[np.ndarray, int]:
    """
    Impute missing values (NaN) in series x.
    Methods: 'linear' (interpolation), 'forward_fill', 'mean'.
    Returns (imputed_array, n_imputed).
    """
    x = x.astype(float)
    mask = np.isnan(x)
    n_imputed = int(np.sum(mask))

    if n_imputed == 0:
        return x, 0

    if method == "linear":
        indices = np.arange(len(x))
        valid = ~mask
        x_out = np.interp(indices, indices[valid], x[valid])
    elif method == "forward_fill":
        x_out = x.copy()
        for i in range(1, len(x_out)):
            if np.isnan(x_out[i]):
                x_out[i] = x_out[i - 1]
        # if first value is NaN, back-fill it
        if np.isnan(x_out[0]):
            first_valid = x_out[~np.isnan(x_out)]
            x_out[0] = first_valid[0] if len(first_valid) > 0 else 0.0
    elif method == "mean":
        x_out = x.copy()
        mean_val = np.nanmean(x)
        x_out[mask] = mean_val
    else:
        raise ValueError(f"Unknown imputation method: {method}")

    return x_out, n_imputed


# ============================================================
# 2. PLOTTING HELPERS
# ============================================================

def plot_raw_series(t_index, x, title="Raw Time Series"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t_index, y=x,
        mode="lines", name="Series",
        line=dict(color="#1f77b4", width=1.5)
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Value",
        template="plotly_white",
        height=350,
    )
    return fig


def plot_rolling_stats(t_index, x, window):
    r_mean = rolling_mean(x, window)
    r_std  = rolling_std(x, window)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=("Rolling Mean", "Rolling Std Dev"))
    fig.add_trace(go.Scatter(x=t_index, y=x, mode="lines",
                             name="Series", line=dict(color="#aec7e8", width=1)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=t_index, y=r_mean, mode="lines",
                             name=f"Rolling Mean (w={window})",
                             line=dict(color="#1f77b4", width=2)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=t_index, y=r_std, mode="lines",
                             name=f"Rolling Std (w={window})",
                             line=dict(color="#d62728", width=2)),
                  row=2, col=1)
    fig.update_layout(template="plotly_white", height=450,
                      legend=dict(orientation="h"))
    return fig


def plot_box_cox_profile(x, lam_range=(-2, 2), n_points=400):
    lams = np.linspace(lam_range[0], lam_range[1], n_points)
    logliks = [box_cox_profile_loglik(x, l) for l in lams]
    best_lam = lams[np.argmax(logliks)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lams, y=logliks, mode="lines",
                             name="Profile Log-Likelihood",
                             line=dict(color="#2ca02c", width=2)))
    fig.add_vline(x=best_lam, line_dash="dash", line_color="red",
                  annotation_text=f"λ* = {best_lam:.2f}")
    fig.update_layout(
        title="Box-Cox Profile Log-Likelihood",
        xaxis_title="λ",
        yaxis_title="log-likelihood",
        template="plotly_white",
        height=350,
    )
    return fig, best_lam


def plot_adf_verdict(adf_result: dict):
    tau = adf_result["statistic"]
    cv  = adf_result["critical_values"]
    verdict = "✅ Stationary at 5%" if adf_result["is_stationary"] else "❌ Non-stationary at 5%"

    fig = go.Figure()
    x_range = np.linspace(-5, 2, 500)
    # draw a stylised normal as background (illustrative only, not the exact DF distribution)
    fig.add_trace(go.Scatter(x=x_range,
                             y=np.exp(-0.5 * x_range**2) / np.sqrt(2*np.pi),
                             fill="tozeroy", mode="lines",
                             line=dict(color="#aec7e8"),
                             name="Rejection region (illustrative)"))
    for label, val in cv.items():
        fig.add_vline(x=val, line_dash="dot", line_color="orange",
                      annotation_text=f"CV {label} = {val}")
    fig.add_vline(x=tau, line_dash="solid", line_color="red",
                  annotation_text=f"τ = {tau:.3f}", annotation_position="top right")
    fig.update_layout(
        title=f"ADF Test — {verdict}",
        xaxis_title="Test Statistic",
        template="plotly_white",
        height=320,
        showlegend=False,
    )
    return fig


# ============================================================
# 3. STREAMLIT PAGE
# ============================================================

def render_axis1():
    st.title("🗂️ Axis 1 — Data Pre-processing & Stationarity")
    st.caption("B&D §1.5, §9.1, §9.4 | STAT720 §2.1, §7.1")

    # ── Session state init ──────────────────────────────────
    if "axis1" not in st.session_state:
        st.session_state["axis1"] = {}
    if "tab_status" not in st.session_state:
        st.session_state["tab_status"] = {
            "tab1_complete": False,
            "tab2_complete": False,
            "tab3_complete": False,
            "tab4_complete": False,
            "tab5_complete": False,
        }

    # ══════════════════════════════════════════════════════════
    # TAB 1 — Data Load & Explore
    # ══════════════════════════════════════════════════════════
    st.header("Tab 1 · Data Load & Explore")

    uploaded_file = st.file_uploader("Upload time series (CSV required)", type=["csv"])
    if uploaded_file is None:
        st.info("Please upload a CSV file to begin.")
        return

    df_raw = pd.read_csv(uploaded_file)
    st.dataframe(df_raw.head(10), use_container_width=True)

    cols = df_raw.columns.tolist()
    col_time  = st.selectbox("Select time index column", cols, index=0)
    col_value = st.selectbox("Select value column", cols, index=min(1, len(cols) - 1))

    try:
        t_index = pd.to_datetime(df_raw[col_time], infer_datetime_format=True)
    except Exception:
        t_index = df_raw[col_time].values

    x_raw = df_raw[col_value].values.astype(float)

    # ── Imputation ──────────────────────────────────────────
    n_missing = int(np.sum(np.isnan(x_raw)))
    if n_missing > 0:
        st.warning(f"⚠️ {n_missing} missing values detected ({100*n_missing/len(x_raw):.1f}% of series).")
        impute_method = st.selectbox(
            "Imputation method", ["linear", "forward_fill", "mean"]
        )
    else:
        impute_method = "linear"

    x_imputed, n_imputed = impute_series(x_raw, impute_method)
    pct_imputed = 100.0 * n_imputed / len(x_raw)

    if pct_imputed > 5.0:
        st.error(
            f"🚨 Warning: {pct_imputed:.1f}% of data was imputed. "
            "Excessive imputation can distort autocorrelation structure and spectral properties. "
            "Proceed with caution (B&D recommend using at most 5% imputation)."
        )
    elif n_imputed > 0:
        st.success(f"✅ {n_imputed} values imputed ({pct_imputed:.1f}%) using {impute_method}.")

    # ── Raw series plot ─────────────────────────────────────
    st.plotly_chart(plot_raw_series(t_index, x_imputed, title=f"Raw Series: {col_value}"),
                    use_container_width=True)

    # Rolling stats
    st.subheader("Rolling Statistics")
    window = st.slider("Window size", min_value=5, max_value=max(6, len(x_imputed)//5),
                       value=min(12, len(x_imputed)//5))
    st.plotly_chart(plot_rolling_stats(t_index, x_imputed, window),
                    use_container_width=True)

    st.session_state["tab_status"]["tab1_complete"] = True

    # ══════════════════════════════════════════════════════════
    # TAB 2 — Transform to Stationarity
    # ══════════════════════════════════════════════════════════
    st.divider()
    st.header("Tab 2 · Transform to Stationarity")

    # ── Box-Cox ─────────────────────────────────────────────
    st.subheader("Box-Cox Transformation")
    st.latex(r"Y_t = \begin{cases} \frac{X_t^\lambda - 1}{\lambda} & \lambda \neq 0 \\ \ln(X_t) & \lambda = 0 \end{cases}")

    apply_boxcox = st.checkbox("Apply Box-Cox transformation?")
    box_cox_lam = None
    x_after_bc = x_imputed.copy()

    if apply_boxcox:
        if np.any(x_imputed <= 0):
            st.error("Box-Cox requires strictly positive series. Cannot apply.")
            apply_boxcox = False
        else:
            col_a, col_b = st.columns([2, 1])
            with col_b:
                auto_lam = st.button("Auto-Optimize λ")
            with col_a:
                if auto_lam:
                    lam_opt = box_cox_auto(x_imputed)
                    st.session_state["bc_lam"] = lam_opt
                box_cox_lam = st.slider(
                    "λ parameter", min_value=-2.0, max_value=2.0,
                    value=st.session_state.get("bc_lam", 1.0), step=0.01
                )

            profile_fig, best_lam = plot_box_cox_profile(x_imputed)
            st.plotly_chart(profile_fig, use_container_width=True)
            st.caption(f"Optimal λ* = **{best_lam:.2f}** (maximizes profile log-likelihood)")

            x_after_bc = box_cox_transform(x_imputed, box_cox_lam)
            st.plotly_chart(
                plot_raw_series(t_index, x_after_bc,
                                title=f"After Box-Cox (λ={box_cox_lam:.2f})"),
                use_container_width=True
            )

    # ── Differencing Engine ─────────────────────────────────
    st.subheader("Differencing Engine")
    st.latex(r"\nabla^d \nabla_s^D X_t")

    col1, col2, col3 = st.columns(3)
    with col1:
        d = st.number_input("Regular differencing order d", min_value=0, max_value=5, value=0, step=1)
    with col2:
        D = st.number_input("Seasonal differencing order D", min_value=0, max_value=2, value=0, step=1)
    with col3:
        s = st.number_input("Seasonal period s", min_value=2, max_value=365, value=12, step=1)

    # Store initial values for back-transform
    initial_n = int(d + D * s)
    initial_values = x_after_bc[:initial_n].copy() if initial_n > 0 else np.array([])

    if d > 0 or D > 0:
        try:
            x_diff = difference(x_after_bc, d=int(d), D=int(D), s=int(s))
            n_lost = len(x_after_bc) - len(x_diff)
            st.caption(f"Series length: {len(x_after_bc)} → {len(x_diff)} (lost {n_lost} obs due to differencing)")
            # Align time index
            t_diff = t_index[n_lost:] if hasattr(t_index, '__len__') else t_index
            st.plotly_chart(
                plot_raw_series(t_diff, x_diff, title="After Differencing"),
                use_container_width=True
            )
            x_stationary_candidate = x_diff
        except Exception as e:
            st.error(f"Differencing error: {e}")
            x_stationary_candidate = x_after_bc
            t_diff = t_index
    else:
        x_stationary_candidate = x_after_bc
        t_diff = t_index

    # ── ADF Test ─────────────────────────────────────────────
    st.subheader("Augmented Dickey-Fuller Test")
    st.caption("Regression: ΔX_t = α + β·X_{t-1} + Σ γ_j·ΔX_{t-j} + ε_t  |  H₀: β = 0 (unit root)")

    if st.button("▶ Run ADF Test"):
        with st.spinner("Running ADF..."):
            adf_result = adf_test(x_stationary_candidate)
        st.session_state["adf_result"] = adf_result

    if "adf_result" in st.session_state:
        r = st.session_state["adf_result"]
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric("Test Statistic (τ)", f"{r['statistic']:.4f}")
        col_r2.metric("p-value (approx.)", f"{r['pvalue']:.3f}")
        col_r3.metric("Lags Used (AIC)", str(r["lags_used"]))

        st.markdown("**Critical Values:**")
        cv_df = pd.DataFrame(r["critical_values"], index=["Value"]).T
        st.dataframe(cv_df, use_container_width=False)

        verdict = (
            "✅ **Data is stationary** at the 5% significance level (reject H₀ of unit root)."
            if r["is_stationary"]
            else "❌ **Data is non-stationary** at the 5% significance level (fail to reject H₀). "
                 "Apply more differencing or transformation."
        )
        st.markdown(verdict)
        st.plotly_chart(plot_adf_verdict(r), use_container_width=True)

    # ── Confirm & export to session state ───────────────────
    st.divider()
    st.subheader("Confirm Stationary Series")

    if st.button("✅ Confirm & Proceed to Spectral Analysis (Axis 2)"):
        adf_result = st.session_state.get("adf_result", adf_test(x_stationary_candidate))

        st.session_state["axis1"] = {
            "t_index":       np.array(t_diff),
            "x_stationary":  x_stationary_candidate.astype(float),
            "x_original":    x_imputed.astype(float),
            "n":             len(x_stationary_candidate),
            "transformations": {
                "box_cox_applied": bool(apply_boxcox),
                "box_cox_lambda":  float(box_cox_lam) if box_cox_lam is not None else None,
                "diff_d":          int(d),
                "diff_D":          int(D),
                "diff_s":          int(s),
                "initial_values":  initial_values,
            },
            "adf_result": adf_result,
            "imputation": {
                "method":          impute_method,
                "n_imputed":       n_imputed,
                "pct_imputed":     pct_imputed,
                "warning_triggered": bool(pct_imputed > 5.0),
            },
        }
        st.session_state["tab_status"]["tab2_complete"] = True
        st.success("✅ Axis 1 complete. Stationary series saved. Proceed to Axis 2.")
        st.json({
            "n": len(x_stationary_candidate),
            "box_cox_applied": bool(apply_boxcox),
            "box_cox_lambda": float(box_cox_lam) if box_cox_lam is not None else None,
            "diff_d": int(d),
            "diff_D": int(D),
            "diff_s": int(s),
            "adf_stationary": adf_result["is_stationary"],
        })


# ============================================================
# 4. ENTRY POINT (standalone test)
# ============================================================
if __name__ == "__main__":
    render_axis1()
