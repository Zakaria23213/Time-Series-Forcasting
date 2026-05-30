"""
Axis 4: Model Validation & Residual Diagnostics
================================================
All statistical functions implemented from scratch.
References: Brockwell & Davis (B&D) §1.6, §5.3, §9.4, §10.2.2
            
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import chi2, norm  # quantile lookup ONLY


# ============================================================
# 1. LJUNG-BOX TEST (from scratch)
# ============================================================

def ljung_box_test(
    z: np.ndarray,
    max_h: int = 20,
    p: int = 0,
    q: int = 0,
) -> dict:
    """
    Ljung-Box portmanteau test on standardized residuals (B&D §1.6, §9.4, eq. 8).

    Q_LB = n(n+2) * sum_{k=1}^{h} rho_hat^2(k) / (n - k)

    Under H0 (model adequate): Q_LB ~ chi^2(h - p - q)  [adjusted d.f.]

    Parameters
    ----------
    z     : standardized residuals Z_hat_t = resid / sigma_hat
    max_h : maximum lag H to test (tests h = 1, 2, ..., max_h)
    p, q  : AR and MA orders of fitted model (subtract from chi^2 d.f.)

    Returns
    -------
    dict with:
        lags    : array 1..max_h
        stats   : Q_LB(h) for each h
        pvalues : p-value for each h
        passed  : True if ALL p-values > 0.05
    """
    n = len(z)
    z_bar = np.mean(z)
    z_c = z - z_bar
    gamma0 = np.dot(z_c, z_c) / n

    if gamma0 < 1e-14:
        return {"lags": np.arange(1, max_h + 1),
                "stats": np.zeros(max_h),
                "pvalues": np.ones(max_h),
                "passed": True}

    # Sample autocorrelations of residuals
    rho = np.zeros(max_h + 1)
    rho[0] = 1.0
    for h in range(1, max_h + 1):
        rho[h] = np.dot(z_c[: n - h], z_c[h:]) / (n * gamma0)

    # Q_LB(h) for h = 1, 2, ..., max_h (cumulative sum)
    lags    = np.arange(1, max_h + 1)
    stats   = np.zeros(max_h)
    pvalues = np.zeros(max_h)

    cumulative_q = 0.0
    for idx, h in enumerate(lags):
        # Add the h-th term
        cumulative_q += rho[h] ** 2 / (n - h)
        q_lb = n * (n + 2) * cumulative_q

        # Adjusted degrees of freedom: h - p - q (minimum 1)
        df = max(1, h - p - q)
        stats[idx]   = q_lb
        pvalues[idx] = 1.0 - chi2.cdf(q_lb, df=df)

    return {
        "lags":    lags,
        "stats":   stats,
        "pvalues": pvalues,
        "passed":  bool(np.all(pvalues > 0.05)),
    }


# ============================================================
# 2. JARQUE-BERA TEST (from scratch)
# ============================================================

def jarque_bera_test(z: np.ndarray) -> dict:
    """
    Jarque-Bera test for normality (B&D §5.3.3, homework eq. 9).

    JB = n * [S^2/6 + (K-3)^2/24]  ~  chi^2(2)  under H0: Normal

    where:
        S = (1/n) * sum((z - z_bar)^3) / sigma_hat^3   (skewness)
        K = (1/n) * sum((z - z_bar)^4) / sigma_hat^4   (kurtosis)

    Returns dict with statistic, pvalue, skewness, kurtosis, passed.
    """
    n = len(z)
    z_bar = np.mean(z)
    z_c   = z - z_bar

    # Central moments
    m2 = np.sum(z_c ** 2) / n
    m3 = np.sum(z_c ** 3) / n
    m4 = np.sum(z_c ** 4) / n

    if m2 < 1e-14:
        return {"statistic": 0.0, "pvalue": 1.0,
                "skewness": 0.0, "kurtosis": 3.0, "passed": True}

    S = m3 / (m2 ** 1.5)       # skewness
    K = m4 / (m2 ** 2)         # kurtosis

    JB = n * (S ** 2 / 6.0 + (K - 3.0) ** 2 / 24.0)
    pvalue = 1.0 - chi2.cdf(JB, df=2)

    return {
        "statistic": float(JB),
        "pvalue":    float(pvalue),
        "skewness":  float(S),
        "kurtosis":  float(K),
        "passed":    bool(pvalue > 0.05),
    }


# ============================================================
# 3. CUMULATIVE PERIODOGRAM + KS BOUNDS (from scratch)
# ============================================================

def cumulative_periodogram_test(z: np.ndarray) -> dict:
    """
    Normalized cumulative periodogram test with Kolmogorov-Smirnov bounds
    (B&D §10.2.2, homework eq. 10-11).

    C(omega_k) = sum_{j=1}^{k} I_Z(lambda_j) / sum_{j=1}^{q} I_Z(lambda_j)

    Under H0 {Z_t} ~ WN(0, sigma^2):
        C(omega_k) should follow a straight line from (0,0) to (0.5, 1).

    95% KS bounds: C(omega) +/- K_0.05 / sqrt(q)
    where K_0.05 = 1.358 (Kolmogorov-Smirnov 5% critical value).

    Parameters
    ----------
    z : standardized residuals

    Returns
    -------
    dict with omega, C_omega, ks_upper, ks_lower, passed, ks_max_deviation
    """
    n = len(z)
    q = (n - 1) // 2

    # Raw periodogram of residuals (manual FFT)
    z_c = z - np.mean(z)
    fft_vals = np.fft.fft(z_c)
    I_z = (np.abs(fft_vals[1 : q + 1]) ** 2) / n

    # Frequencies omega_k = k / (2q) in [0, 0.5]
    omega = np.arange(1, q + 1) / (2.0 * q)

    # Normalized cumulative periodogram
    total_power = np.sum(I_z)
    if total_power < 1e-14:
        C_omega = omega  # degenerate: return straight line
    else:
        C_omega = np.cumsum(I_z) / total_power

    # KS bounds: straight line +/- K_0.05 / sqrt(q)
    K_005 = 1.358
    straight_line = omega / 0.5   # = 2*omega, maps [0,0.5] -> [0,1]
    ks_bound  = K_005 / np.sqrt(q)
    ks_upper  = np.minimum(straight_line + ks_bound, 1.0)
    ks_lower  = np.maximum(straight_line - ks_bound, 0.0)

    # Pass: max |C(omega) - straight_line| <= K_0.05 / sqrt(q)
    # (This is the correct KS test — not a pointwise band check)
    max_deviation = float(np.max(np.abs(C_omega - straight_line)))
    within_bounds = bool(max_deviation <= ks_bound)

    return {
        "omega":          omega,
        "C_omega":        C_omega,
        "straight_line":  straight_line,
        "ks_upper":       ks_upper,
        "ks_lower":       ks_lower,
        "ks_bound":       ks_bound,
        "passed":         bool(within_bounds),
        "ks_max_deviation": max_deviation,
        "q":              q,
    }


# ============================================================
# 4. SMOOTHED SPECTRAL DENSITY OF RESIDUALS
# ============================================================

def residual_spectral_density(z: np.ndarray, M: int = None) -> dict:
    """
    Compute smoothed spectral density of residuals using Bartlett lag-window.
    For WN standardized residuals: f(lambda) should be flat at 1/(2*pi).

    Uses Bartlett window with M = floor(sqrt(n)) as default bandwidth.
    Returns freqs, f_hat, ci_lower, ci_upper, flat_level.
    """
    n = len(z)
    if M is None:
        M = max(3, int(np.floor(np.sqrt(n))))

    # Autocovariances
    z_c = z - np.mean(z)
    gamma = np.zeros(M + 1)
    for h in range(M + 1):
        gamma[h] = np.dot(z_c[: n - h], z_c[h:]) / n

    # Fourier frequencies
    q_freq = (n - 1) // 2
    freqs = 2 * np.pi * np.arange(1, q_freq + 1) / n

    # Bartlett weights w(h/M) = 1 - |h/M|
    w = np.array([1.0 - h / M for h in range(M + 1)])

    # Smoothed estimate
    f_hat = np.zeros(len(freqs))
    for k, lam in enumerate(freqs):
        val = w[0] * gamma[0]
        for h in range(1, M + 1):
            val += 2.0 * w[h] * gamma[h] * np.cos(h * lam)
        f_hat[k] = max(val / (2 * np.pi), 1e-14)

    # Equivalent d.f. for Bartlett: nu = 2*n / sum(w^2)
    w_full = np.concatenate([w[1:][::-1], w])
    sum_w2 = np.sum(w_full ** 2)
    nu = max(2.0, 2.0 * n / sum_w2)

    # 95% CI
    ci_lower = nu * f_hat / chi2.ppf(0.975, df=nu)
    ci_upper = nu * f_hat / chi2.ppf(0.025, df=nu)

    flat_level = 1.0 / (2.0 * np.pi)

    return {
        "freqs":       freqs,
        "f_hat":       f_hat,
        "ci_lower":    ci_lower,
        "ci_upper":    ci_upper,
        "flat_level":  flat_level,
        "nu":          nu,
        "M":           M,
    }


# ============================================================
# 5. QQ-PLOT DATA (from scratch)
# ============================================================

def qq_normal_data(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute theoretical vs sample quantiles for a Normal QQ-plot.
    Returns (theoretical_quantiles, sample_quantiles).
    """
    n = len(z)
    z_sorted = np.sort(z)
    # Plotting positions: (i - 0.5) / n  (Hazen formula, unbiased)
    probs = (np.arange(1, n + 1) - 0.5) / n
    theoretical = norm.ppf(probs)
    return theoretical, z_sorted


def kde_estimate(z: np.ndarray, x_grid: np.ndarray, bw: float = None) -> np.ndarray:
    """
    Gaussian kernel density estimate (from scratch).
    Silverman's rule for bandwidth: h = 1.06 * sigma_hat * n^(-1/5)
    """
    n = len(z)
    if bw is None:
        sigma_hat = np.std(z, ddof=1)
        bw = 1.06 * sigma_hat * n ** (-0.2)
        bw = max(bw, 1e-6)

    kde = np.zeros(len(x_grid))
    for xi in z:
        u = (x_grid - xi) / bw
        kde += np.exp(-0.5 * u ** 2) / (np.sqrt(2 * np.pi) * bw)
    kde /= n
    return kde


# ============================================================
# 6. PLOTTING HELPERS
# ============================================================

def plot_ljung_box(lb_result: dict, p: int, q: int) -> go.Figure:
    lags    = lb_result["lags"]
    pvalues = lb_result["pvalues"]
    colors  = ["#d62728" if pv < 0.05 else "#2ca02c" for pv in pvalues]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=lags, y=pvalues,
        marker_color=colors,
        name="p-value",
        hovertemplate="Lag %{x}: p=%{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=0.05, line_dash="dash", line_color="red",
                  annotation_text="α = 0.05")
    fig.update_layout(
        title=f"Ljung-Box p-values (adjusted df = h − {p+q})",
        xaxis_title="Lag h",
        yaxis_title="p-value",
        yaxis_range=[0, 1],
        template="plotly_white",
        height=320,
    )
    return fig


def plot_cumulative_periodogram(cp: dict) -> go.Figure:
    fig = go.Figure()

    # KS band
    fig.add_trace(go.Scatter(
        x=np.concatenate([cp["omega"], cp["omega"][::-1]]),
        y=np.concatenate([cp["ks_upper"], cp["ks_lower"][::-1]]),
        fill="toself", fillcolor="rgba(255,127,14,0.2)",
        line=dict(color="rgba(0,0,0,0)"),
        name=f"95% KS band (±{cp['ks_bound']:.3f})",
    ))
    # Straight line reference
    fig.add_trace(go.Scatter(
        x=cp["omega"], y=cp["straight_line"],
        mode="lines", line=dict(color="gray", dash="dash", width=1),
        name="WN reference line",
    ))
    # C(omega)
    color = "#2ca02c" if cp["passed"] else "#d62728"
    fig.add_trace(go.Scatter(
        x=cp["omega"], y=cp["C_omega"],
        mode="lines", line=dict(color=color, width=2),
        name="C(ω)",
    ))

    verdict = "✅ PASS" if cp["passed"] else "❌ FAIL"
    fig.update_layout(
        title=f"Cumulative Periodogram — {verdict}",
        xaxis_title="ω (frequency)",
        yaxis_title="C(ω)",
        template="plotly_white",
        height=320,
        legend=dict(orientation="h", y=-0.25),
    )
    return fig


def plot_residual_spectrum(rs: dict) -> go.Figure:
    fig = go.Figure()
    # CI band
    fig.add_trace(go.Scatter(
        x=np.concatenate([rs["freqs"], rs["freqs"][::-1]]),
        y=np.concatenate([rs["ci_upper"], rs["ci_lower"][::-1]]),
        fill="toself", fillcolor="rgba(31,119,180,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="95% CI",
    ))
    # Smoothed estimate
    fig.add_trace(go.Scatter(
        x=rs["freqs"], y=rs["f_hat"],
        mode="lines", line=dict(color="#1f77b4", width=2),
        name=f"f̂_Z(λ) [Bartlett M={rs['M']}]",
    ))
    # Flat level 1/(2pi)
    fig.add_hline(
        y=rs["flat_level"], line_dash="dash", line_color="red",
        annotation_text=f"1/(2π) = {rs['flat_level']:.4f}",
    )
    fig.update_layout(
        title="Smoothed Spectral Density of Residuals (should be flat at 1/2π)",
        xaxis_title="Frequency λ",
        yaxis_title="f̂_Z(λ)",
        template="plotly_white",
        height=320,
    )
    return fig


def build_2x3_diagnostic_grid(z: np.ndarray, n_orig: int) -> go.Figure:
    """
    Build the mandatory 2×3 diagnostic plot grid (homework §2.4.3).

    Layout:
        [1,1] Standardized residuals over time
        [1,2] ACF of residuals
        [1,3] PACF of residuals
        [2,1] QQ-plot
        [2,2] Histogram + KDE + N(0,1)
        [2,3] Cumulative periodogram
    """
    from axis3 import sample_acf, sample_pacf_durbin_levinson, acf_ci_bound

    n    = len(z)
    bound = acf_ci_bound(n)
    max_lag = min(30, n // 4)

    acf_z  = sample_acf(z, max_lag)
    pacf_z = sample_pacf_durbin_levinson(z, max_lag)
    lags   = np.arange(0, max_lag + 1)

    theo_q, sample_q = qq_normal_data(z)
    x_grid = np.linspace(min(z) - 1, max(z) + 1, 300)
    kde_vals  = kde_estimate(z, x_grid)
    norm_vals = norm.pdf(x_grid, 0, 1)
    cp = cumulative_periodogram_test(z)

    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=(
            "① Standardized Residuals",
            "② ACF of Residuals",
            "③ PACF of Residuals",
            "④ QQ-Plot (Normal)",
            "⑤ Histogram + KDE + N(0,1)",
            "⑥ Cumulative Periodogram",
        ),
        vertical_spacing=0.18,
        horizontal_spacing=0.08,
    )

    # ① Residuals over time
    fig.add_trace(
        go.Scatter(x=np.arange(n), y=z, mode="lines",
                   line=dict(color="#1f77b4", width=0.8), name="Z̃_t"),
        row=1, col=1,
    )
    fig.add_hline(y=0,    line_color="black", line_width=0.5, row=1, col=1)
    fig.add_hline(y=+2.0, line_dash="dash",  line_color="red",
                  line_width=0.8, row=1, col=1)
    fig.add_hline(y=-2.0, line_dash="dash",  line_color="red",
                  line_width=0.8, row=1, col=1)

    # ② ACF
    acf_colors = ["#d62728" if abs(v) > bound else "#1f77b4" for v in acf_z]
    fig.add_trace(
        go.Bar(x=lags, y=acf_z, marker_color=acf_colors,
               name="ACF", showlegend=False),
        row=1, col=2,
    )
    for sign in [1, -1]:
        fig.add_hline(y=sign * bound, line_dash="dash", line_color="red",
                      line_width=0.8, row=1, col=2)

    # ③ PACF
    pacf_colors = ["#d62728" if abs(v) > bound else "#1f77b4" for v in pacf_z]
    fig.add_trace(
        go.Bar(x=lags, y=pacf_z, marker_color=pacf_colors,
               name="PACF", showlegend=False),
        row=1, col=3,
    )
    for sign in [1, -1]:
        fig.add_hline(y=sign * bound, line_dash="dash", line_color="red",
                      line_width=0.8, row=1, col=3)

    # ④ QQ-Plot
    fig.add_trace(
        go.Scatter(x=theo_q, y=sample_q, mode="markers",
                   marker=dict(color="#1f77b4", size=3), name="QQ"),
        row=2, col=1,
    )
    # 45-degree reference line
    lo, hi = min(theo_q), max(theo_q)
    fig.add_trace(
        go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                   line=dict(color="red", dash="dash", width=1.5),
                   name="45°", showlegend=False),
        row=2, col=1,
    )

    # ⑤ Histogram + KDE + N(0,1)
    fig.add_trace(
        go.Histogram(x=z, nbinsx=30, histnorm="probability density",
                     marker_color="#aec7e8", opacity=0.6, name="Histogram"),
        row=2, col=2,
    )
    fig.add_trace(
        go.Scatter(x=x_grid, y=kde_vals, mode="lines",
                   line=dict(color="#1f77b4", width=2), name="KDE"),
        row=2, col=2,
    )
    fig.add_trace(
        go.Scatter(x=x_grid, y=norm_vals, mode="lines",
                   line=dict(color="red", dash="dash", width=1.5),
                   name="N(0,1)"),
        row=2, col=2,
    )

    # ⑥ Cumulative Periodogram
    # KS band
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([cp["omega"], cp["omega"][::-1]]),
            y=np.concatenate([cp["ks_upper"], cp["ks_lower"][::-1]]),
            fill="toself", fillcolor="rgba(255,127,14,0.2)",
            line=dict(color="rgba(0,0,0,0)"), showlegend=False,
        ),
        row=2, col=3,
    )
    fig.add_trace(
        go.Scatter(x=cp["omega"], y=cp["straight_line"], mode="lines",
                   line=dict(color="gray", dash="dash", width=1),
                   showlegend=False),
        row=2, col=3,
    )
    cp_color = "#2ca02c" if cp["passed"] else "#d62728"
    fig.add_trace(
        go.Scatter(x=cp["omega"], y=cp["C_omega"], mode="lines",
                   line=dict(color=cp_color, width=1.5),
                   name="C(ω)", showlegend=False),
        row=2, col=3,
    )

    fig.update_layout(
        height=680,
        template="plotly_white",
        title_text="2×3 Diagnostic Grid — Model Validation",
        showlegend=False,
    )
    return fig


def build_verdict(lb: dict, jb: dict, cp: dict) -> tuple[str, bool]:
    """
    Build the final verdict text box (homework §2.4.4).
    Returns (verdict_text, model_is_adequate).
    """
    def status(passed): return "✅ PASS" if passed else "❌ FAIL"

    lb_min_p = float(np.min(lb["pvalues"]))
    lines = [
        "=" * 42,
        "     MODEL VALIDATION SUMMARY",
        "=" * 42,
        f"Ljung-Box Test (h=20):    p_min = {lb_min_p:.4f}   {status(lb['passed'])}",
        f"Jarque-Bera Test:         p     = {jb['pvalue']:.4f}   {status(jb['passed'])}",
        f"  Skewness = {jb['skewness']:.4f},  Kurtosis = {jb['kurtosis']:.4f}",
        f"Cumulative Periodogram:                {status(cp['passed'])}",
        f"  Max KS deviation = {cp['ks_max_deviation']:.4f}",
        "-" * 42,
    ]

    adequate = lb["passed"] and jb["passed"] and cp["passed"]

    if adequate:
        lines += [
            "VERDICT: ✅ MODEL IS ADEQUATE.",
            "Residuals are consistent with",
            "Gaussian White Noise.",
            "Proceed to Forecasting (Tab 6).",
        ]
    else:
        failed = []
        if not lb["passed"]: failed.append("Ljung-Box")
        if not jb["passed"]: failed.append("Jarque-Bera")
        if not cp["passed"]: failed.append("Cumul. Periodogram")
        lines += [
            "VERDICT: ❌ MODEL IS INADEQUATE.",
            f"Failed: {', '.join(failed)}.",
            "Return to Tab 4 (Model ID) and",
            "consider alternative specifications.",
            "Forecasting tab remains DISABLED.",
        ]

    lines.append("=" * 42)
    return "\n".join(lines), adequate


# ============================================================
# 7. STREAMLIT PAGE
# ============================================================

def render_axis4():
    st.title("🔍 Axis 4 — Model Validation & Residual Diagnostics")
    st.caption("B&D §1.6, §5.3, §9.4, §10.2.2 | STAT720 §6")

    # ── Guard ──────────────────────────────────────────────
    if "axis3" not in st.session_state or not st.session_state.get("tab_status", {}).get("tab4_complete"):
        st.warning("⚠️ Complete Axis 3 (model fitting) before running diagnostics.")
        return

    a3 = st.session_state["axis3"]
    z  = a3["residuals"]          # standardized residuals
    n  = len(z)
    p  = a3["model_order"]["p"]
    q  = a3["model_order"]["q"]
    P  = a3["model_order"]["P"]
    Q  = a3["model_order"]["Q"]

    model_str = (
        f"ARIMA({p},{a3['model_order']['d']},{q})"
        + (f"×({P},{a3['model_order']['D']},{Q}){a3['model_order']['s']}"
           if a3["model_order"]["s"] > 0 else "")
    )

    st.info(f"Validating model: **{model_str}** — n = {n} standardized residuals.")

    # ══════════════════════════════════════════════════════
    # RUN ALL DIAGNOSTICS BUTTON
    # ══════════════════════════════════════════════════════
    if st.button("▶ Run All Diagnostics", type="primary"):
        with st.spinner("Computing all diagnostic tests..."):
            max_h = min(30, n // 3)
            lb = ljung_box_test(z, max_h=max_h, p=p, q=q)
            jb = jarque_bera_test(z)
            cp = cumulative_periodogram_test(z)
            rs = residual_spectral_density(z)
            verdict_text, adequate = build_verdict(lb, jb, cp)

        st.session_state["axis4_results"] = {
            "lb": lb, "jb": jb, "cp": cp, "rs": rs,
            "verdict_text": verdict_text,
            "model_is_adequate": adequate,
        }
        st.success("✅ Diagnostics complete.")

    if "axis4_results" not in st.session_state:
        return

    res = st.session_state["axis4_results"]
    lb  = res["lb"]
    jb  = res["jb"]
    cp  = res["cp"]
    rs  = res["rs"]

    # ══════════════════════════════════════════════════════
    # SECTION A — Time Domain Tests
    # ══════════════════════════════════════════════════════
    st.header("A · Time Domain White Noise Tests")

    # Ljung-Box
    st.subheader("Ljung-Box Portmanteau Test")
    st.latex(
        r"Q_{LB}(h) = n(n+2)\sum_{k=1}^{h}\frac{\hat{\rho}^2_k(\hat{Z})}{n-k}"
        r"\quad \sim \chi^2_{h-p-q}"
    )
    col1, col2 = st.columns(2)
    col1.metric("Min p-value across lags", f"{np.min(lb['pvalues']):.4f}")
    col2.metric("Result", "✅ PASS" if lb["passed"] else "❌ FAIL")
    st.plotly_chart(plot_ljung_box(lb, p, q), use_container_width=True)

    if not lb["passed"]:
        failed_lags = lb["lags"][lb["pvalues"] < 0.05]
        st.error(
            f"Ljung-Box fails at lags: {list(failed_lags)}. "
            "Significant autocorrelation remains in residuals — model is misspecified."
        )

    # Jarque-Bera
    st.subheader("Jarque-Bera Normality Test")
    st.latex(
        r"JB = \frac{n}{6}\left[S^2 + \frac{(K-3)^2}{4}\right] \sim \chi^2_2"
    )
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("JB Statistic", f"{jb['statistic']:.4f}")
    col_b.metric("p-value",      f"{jb['pvalue']:.4f}")
    col_c.metric("Skewness",     f"{jb['skewness']:.4f}")
    col_d.metric("Kurtosis",     f"{jb['kurtosis']:.4f}")
    st.metric("Result", "✅ PASS" if jb["passed"] else "❌ FAIL")

    if not jb["passed"]:
        st.warning(
            "Jarque-Bera rejects normality. Prediction intervals from Axis 5 "
            "should be interpreted with caution — they rely on Gaussian innovations."
        )

    # ══════════════════════════════════════════════════════
    # SECTION B — Frequency Domain Tests
    # ══════════════════════════════════════════════════════
    st.header("B · Frequency Domain White Noise Tests")

    # Cumulative periodogram
    st.subheader("Cumulative Periodogram + KS Bounds")
    st.latex(
        r"C(\omega_k) = \frac{\sum_{j=1}^{k} I_Z(\lambda_j)}{\sum_{j=1}^{q} I_Z(\lambda_j)}"
        r"\quad \text{KS bounds: } C(\omega) \pm \frac{1.358}{\sqrt{q}}"
    )
    col_e, col_f = st.columns(2)
    col_e.metric("Max KS deviation", f"{cp['ks_max_deviation']:.4f}")
    col_f.metric("Result", "✅ PASS" if cp["passed"] else "❌ FAIL")
    st.plotly_chart(plot_cumulative_periodogram(cp), use_container_width=True)

    # Residual spectral density
    st.subheader("Smoothed Spectral Density of Residuals")
    st.caption(f"Should be flat at 1/(2π) = {rs['flat_level']:.4f}  |  Bartlett M={rs['M']}")
    st.plotly_chart(plot_residual_spectrum(rs), use_container_width=True)

    # ══════════════════════════════════════════════════════
    # SECTION C — 2×3 Diagnostic Grid
    # ══════════════════════════════════════════════════════
    st.header("C · Diagnostic Plot Grid (2×3)")
    a1_n = st.session_state["axis1"]["n"]
    fig_grid = build_2x3_diagnostic_grid(z, n_orig=a1_n)
    st.plotly_chart(fig_grid, use_container_width=True)

    # ══════════════════════════════════════════════════════
    # SECTION D — Final Verdict
    # ══════════════════════════════════════════════════════
    st.header("D · Final Verdict")

    adequate = res["model_is_adequate"]
    verdict_text = res["verdict_text"]

    if adequate:
        st.success(verdict_text)
    else:
        st.error(verdict_text)

    # ── Export to session state ─────────────────────────
    st.divider()
    if adequate:
        if st.button("✅ Confirm Validation & Proceed to Forecasting"):
            st.session_state["axis4"] = {
                "ljung_box": {
                    "lags":    lb["lags"],
                    "stats":   lb["stats"],
                    "pvalues": lb["pvalues"],
                    "passed":  lb["passed"],
                },
                "jarque_bera": {
                    "statistic": jb["statistic"],
                    "pvalue":    jb["pvalue"],
                    "skewness":  jb["skewness"],
                    "kurtosis":  jb["kurtosis"],
                    "passed":    jb["passed"],
                },
                "cum_periodogram": {
                    "omega":          cp["omega"],
                    "C_omega":        cp["C_omega"],
                    "ks_upper":       cp["ks_upper"],
                    "ks_lower":       cp["ks_lower"],
                    "passed":         cp["passed"],
                },
                "model_is_adequate": True,
                "verdict_text": verdict_text,
            }
            st.session_state["tab_status"]["tab5_complete"] = True
            st.success("✅ Axis 4 complete. Proceed to Axis 5 — Forecasting.")
    else:
        st.error(
            "Model failed validation. Return to Axis 3 and try a different model. "
            "Forecasting tab remains disabled."
        )
        st.session_state["tab_status"]["tab5_complete"] = False


# ============================================================
# 8. ENTRY POINT
# ============================================================
if __name__ == "__main__":
    render_axis4()
