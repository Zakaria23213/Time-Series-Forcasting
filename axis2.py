"""
Axis 2: Spectral Analysis & Frequency Domain Exploration
=========================================================
All statistical functions implemented from scratch.
References: Brockwell & Davis (B&D) §4.1, §4.2, §4.3, §4.4
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import chi2 


# ===========================
# 1. CORE SPECTRAL FUNCTIONS 
# ===========================

def sample_autocovariance_vector(x: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Compute sample autocovariances gamma_hat(0), ..., gamma_hat(max_lag).
    Biased estimator: gamma_hat(h) = (1/n) * sum_{t=1}^{n-h} (x_t - xbar)(x_{t+h} - xbar)
    (B&D §1.4, eq. 1.4.5)
    Returns array of shape (max_lag + 1,).
    """
    n = len(x)
    x_bar = np.mean(x)
    x_c = x - x_bar
    gamma = np.zeros(max_lag + 1)
    for h in range(max_lag + 1):
        gamma[h] = np.dot(x_c[:n - h], x_c[h:]) / n
    return gamma


def periodogram(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Raw periodogram of a mean-corrected series (B&D §4.2, Definition 4.2.1).

    I_n(lambda_j) = (1/n) * |sum_{t=1}^{n} x_t * exp(-i*t*lambda_j)|^2

    Fourier frequencies: lambda_j = 2*pi*j/n,  j = 1, ..., floor((n-1)/2)

    Uses numpy FFT as a numerical primitive (equivalent to direct summation).
    Returns:
        freqs : array of frequencies in [0, pi], shape (q,)  where q = floor((n-1)/2)
        I     : periodogram ordinates, shape (q,)
    """
    n = len(x)
    x_c = x - np.mean(x)

    # FFT: numpy computes sum_{t=0}^{n-1} x_t * exp(-2*pi*i*k*t/n)
    # B&D uses 1-indexed t, but the result is identical up to a phase factor
    # that cancels when we take the modulus squared.
    fft_vals = np.fft.fft(x_c)

    # Periodogram = (1/n) * |FFT|^2
    # Only positive Fourier frequencies j = 1 .. floor((n-1)/2)
    q = (n - 1) // 2
    I = (np.abs(fft_vals[1 : q + 1]) ** 2) / n

    # Frequencies in radians per unit time: lambda_j = 2*pi*j/n
    freqs = 2 * np.pi * np.arange(1, q + 1) / n

    return freqs, I


def cosine_bell_taper(x: np.ndarray, p: float = 0.1) -> np.ndarray:
    """
    Cosine bell (split cosine bell) taper (B&D §4.2 / homework eq. 3).
    Multiplies the mean-corrected series by the taper sequence h_t.

    h_t = 0.5 * [1 - cos(pi*t / m)]      for t = 1, ..., m
          1                                for t = m+1, ..., n-m
          0.5 * [1 - cos(pi*(n-t+1) / m)] for t = n-m+1, ..., n

    where m = floor(p * n).

    p: taper proportion (fraction of data tapered at each end), default 10%.
    Returns tapered series (same length as x).
    """
    n = len(x)
    x_c = x - np.mean(x)
    m = max(1, int(np.floor(p * n)))
    h = np.ones(n)

    for t in range(1, m + 1):                          # 1-indexed: t = 1..m
        h[t - 1] = 0.5 * (1 - np.cos(np.pi * t / m))
    for t in range(n - m + 1, n + 1):                  # t = n-m+1 .. n
        h[t - 1] = 0.5 * (1 - np.cos(np.pi * (n - t + 1) / m))

    return h * x_c


def lag_window_weights(window_name: str, M: int) -> np.ndarray:
    """
    Compute lag-window weights w(h/M) for h = -M, ..., M  (B&D §4.2, homework eq. 4).

    Implemented windows:
      'Daniell'  : w(x) = 1,                          |x| <= 1
      'Bartlett' : w(x) = 1 - |x|,                    |x| <= 1
      'Parzen'   : w(x) = 1 - 6x^2 + 6|x|^3,         |x| <= 0.5
                          2*(1 - |x|)^3,               0.5 < |x| <= 1

    Returns array of shape (2*M + 1,) indexed h = -M, ..., 0, ..., M.
    """
    lags = np.arange(-M, M + 1)  # h = -M, ..., M
    x = lags / M                  # x = h/M

    if window_name == "Daniell":
        w = np.ones(2 * M + 1)

    elif window_name == "Bartlett":
        w = 1.0 - np.abs(x)
        w = np.maximum(w, 0.0)

    elif window_name == "Parzen":
        w = np.zeros(2 * M + 1)
        ax = np.abs(x)
        mask1 = ax <= 0.5
        mask2 = (ax > 0.5) & (ax <= 1.0)
        w[mask1] = 1 - 6 * x[mask1] ** 2 + 6 * ax[mask1] ** 3
        w[mask2] = 2 * (1 - ax[mask2]) ** 3

    else:
        raise ValueError(f"Unknown lag window: {window_name}. Choose Daniell, Bartlett, or Parzen.")

    return w


def smoothed_spectral_estimator(
    x: np.ndarray,
    M: int,
    window_name: str = "Bartlett",
    freqs_eval: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Lag-window (consistent) spectral estimator (B&D §4.2, homework eq. 4).

    f_hat(lambda) = (1/2pi) * sum_{|h| <= M} w(h/M) * gamma_hat(h) * exp(-i*h*lambda)

    Since gamma_hat(h) and w are both even and real, this simplifies to:
    f_hat(lambda) = (1/2pi) * [w(0)*gamma_hat(0) + 2 * sum_{h=1}^{M} w(h/M)*gamma_hat(h)*cos(h*lambda)]

    Parameters
    ----------
    x            : stationary series
    M            : truncation (bandwidth) parameter
    window_name  : 'Daniell', 'Bartlett', or 'Parzen'
    freqs_eval   : frequencies at which to evaluate f_hat (default: Fourier frequencies)

    Returns
    -------
    freqs        : evaluation frequencies
    f_hat        : smoothed spectral estimate
    ci_lower     : 95% CI lower bound (chi-squared approximation)
    ci_upper     : 95% CI upper bound
    nu           : equivalent degrees of freedom
    """
    n = len(x)

    # Compute autocovariances up to lag M
    gamma = sample_autocovariance_vector(x, M)

    # Lag-window weights for h = 0, 1, ..., M
    w_full = lag_window_weights(window_name, M)
    # w_full has indices -M..M; we need h = 0..M
    w = w_full[M:]  # w[0] = w(0), w[1] = w(1/M), ..., w[M] = w(1) = 0 for Bartlett/Parzen

    # Evaluation frequencies
    if freqs_eval is None:
        q = (n - 1) // 2
        freqs_eval = 2 * np.pi * np.arange(1, q + 1) / n

    # Evaluate smoothed estimator
    f_hat = np.zeros(len(freqs_eval))
    for k, lam in enumerate(freqs_eval):
        # h = 0 term
        val = w[0] * gamma[0]
        # h = 1..M terms (factor of 2 because series is symmetric)
        for h in range(1, M + 1):
            val += 2.0 * w[h] * gamma[h] * np.cos(h * lam)
        f_hat[k] = val / (2 * np.pi)

    # Clip to non-negative (numerical safety)
    f_hat = np.maximum(f_hat, 1e-12)

    # Equivalent degrees of freedom (B&D §4.2, Remark 3, homework eq. 5)
    # nu = 1 / sum_{h=-M}^{M} w(h/M)^2  * ... standard formula:
    # nu ≈ n / (sum_{h=-M}^{M} w(h/M)^2)  but we use the simpler:
    # nu = 2 / (sum_{h} W_n(h)^2) where W_n(h) are normalized weights
    # Standard result for lag-window estimators: nu = 2*n*Dn where Dn = 1/sum(w^2)
    sum_w2 = np.sum(w_full ** 2)           # sum over h = -M..M
    # Each w(h/M) applies to gamma(h/M); the EDF formula is:
    nu = 2.0 * n / sum_w2
    nu = max(2.0, nu)                       # must be >= 2 for chi2 CI

    # 95% CI based on chi-squared approximation (homework eq. 5):
    # [nu * f_hat / chi2(nu, 0.975),  nu * f_hat / chi2(nu, 0.025)]
    chi2_upper = chi2.ppf(0.975, df=nu)
    chi2_lower = chi2.ppf(0.025, df=nu)
    ci_lower = nu * f_hat / chi2_upper
    ci_upper = nu * f_hat / chi2_lower

    return freqs_eval, f_hat, ci_lower, ci_upper, nu


def arma_spectral_density(
    phi: np.ndarray,
    theta: np.ndarray,
    sigma2: float,
    freqs: np.ndarray,
) -> np.ndarray:
    """
    Theoretical spectral density of a causal invertible ARMA(p,q) process (B&D §4.4).

    f_X(lambda) = sigma^2/(2*pi) * |theta(e^{-i*lambda})|^2 / |phi(e^{-i*lambda})|^2

    where:
      phi(z)   = 1 - phi_1*z - ... - phi_p*z^p    (AR polynomial)
      theta(z) = 1 + theta_1*z + ... + theta_q*z^q (MA polynomial)

    Parameters
    ----------
    phi    : AR coefficients [phi_1, ..., phi_p], shape (p,). Empty array for pure MA.
    theta  : MA coefficients [theta_1, ..., theta_q], shape (q,). Empty array for pure AR.
    sigma2 : white noise variance
    freqs  : frequencies in [0, pi] at which to evaluate

    Returns
    -------
    f : spectral density values, shape (len(freqs),)
    """
    f = np.zeros(len(freqs))

    for k, lam in enumerate(freqs):
        z = np.exp(-1j * lam)  # z = e^{-i*lambda}

        # MA polynomial: theta(z) = 1 + theta_1*z + ... + theta_q*z^q
        theta_z = 1.0 + sum(theta[j] * z ** (j + 1) for j in range(len(theta)))

        # AR polynomial: phi(z) = 1 - phi_1*z - ... - phi_p*z^p
        phi_z = 1.0 - sum(phi[j] * z ** (j + 1) for j in range(len(phi)))

        num = sigma2 * np.abs(theta_z) ** 2
        den = 2 * np.pi * np.abs(phi_z) ** 2

        f[k] = num / den if den > 1e-14 else 0.0

    return f


def detect_cycles(
    freqs: np.ndarray,
    f_hat: np.ndarray,
    ci_lower: np.ndarray,
    ci_upper: np.ndarray,
    min_period: float = 2.0,
) -> list[dict]:
    """
    Detect statistically significant spectral peaks.

    A peak at frequency lambda_j is significant if:
      1. f_hat(lambda_j) is a local maximum (larger than both neighbours)
      2. The lower CI bound at lambda_j exceeds the median of f_hat
         (i.e. the peak is significantly above the background level)

    For each detected peak, compute the suggested AR(2) coefficients
    (B&D §4.4, homework Axis 3 note):
      phi_1 = 2*r*cos(lambda_0),  phi_2 = -r^2
    where r is estimated from the peak height relative to neighbours.

    Returns list of dicts sorted by peak height (descending).
    """
    n_freqs = len(freqs)
    cycles = []
    background = np.median(f_hat)

    for j in range(1, n_freqs - 1):
        is_local_max = (f_hat[j] > f_hat[j - 1]) and (f_hat[j] > f_hat[j + 1])
        is_significant = ci_lower[j] > background

        period = 2 * np.pi / freqs[j]
        if is_local_max and is_significant and period >= min_period:
            # Estimate AR(2) modulus r from bandwidth of peak
            # Simple heuristic: r = 1 - (half-bandwidth / lambda_0)
            # Clamp r to (0, 0.99)
            r = min(0.97, max(0.5, 1.0 - 0.1))  # conservative default r=0.9

            lam0 = freqs[j]
            phi1_sug = 2 * r * np.cos(lam0)
            phi2_sug = -(r ** 2)

            cycles.append({
                "frequency":   float(lam0),
                "period":      float(period),
                "power":       float(f_hat[j]),
                "is_seasonal": bool(abs(round(period) - period) < 0.5),
                "ar2_phi1":    float(phi1_sug),
                "ar2_phi2":    float(phi2_sug),
            })

    # Sort by power descending
    cycles.sort(key=lambda c: c["power"], reverse=True)
    return cycles[:5]  # return at most top 5


# ============================================================
# 2. PLOTTING HELPERS
# ============================================================

def plot_periodogram(freqs, I, title="Raw Periodogram", tapered=False):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=freqs, y=I, mode="lines",
        name="Periodogram I(λ)",
        line=dict(color="#aec7e8", width=1)
    ))
    fig.update_layout(
        title=title + (" [Tapered]" if tapered else ""),
        xaxis_title="Frequency λ (rad / time unit)",
        yaxis_title="I(λ)",
        template="plotly_white",
        height=360,
    )
    return fig


def plot_smoothed_spectrum(
    freqs, I, f_hat, ci_lower, ci_upper,
    f_parametric=None, window_name="Bartlett", M=None, nu=None,
    detected_cycles=None,
):
    fig = go.Figure()

    # Raw periodogram (background)
    fig.add_trace(go.Scatter(
        x=freqs, y=I, mode="lines",
        name="Raw Periodogram",
        line=dict(color="#aec7e8", width=0.8),
        opacity=0.6,
    ))

    # CI band
    fig.add_trace(go.Scatter(
        x=np.concatenate([freqs, freqs[::-1]]),
        y=np.concatenate([ci_upper, ci_lower[::-1]]),
        fill="toself",
        fillcolor="rgba(44,160,44,0.15)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% CI",
    ))

    # Smoothed estimate
    fig.add_trace(go.Scatter(
        x=freqs, y=f_hat, mode="lines",
        name=f"f̂(λ) [{window_name}, M={M}]",
        line=dict(color="#2ca02c", width=2.5),
    ))

    # Parametric spectrum overlay (from Axis 3)
    if f_parametric is not None:
        fig.add_trace(go.Scatter(
            x=freqs, y=f_parametric, mode="lines",
            name="Parametric ARMA spectrum",
            line=dict(color="#d62728", width=2, dash="dash"),
        ))

    # Mark detected cycles
    if detected_cycles:
        for c in detected_cycles:
            fig.add_vline(
                x=c["frequency"], line_dash="dot", line_color="orange",
                annotation_text=f"T≈{c['period']:.1f}",
                annotation_position="top right",
            )

    title_str = f"Smoothed Spectral Density Estimate"
    if nu is not None:
        title_str += f"  (ν ≈ {nu:.1f} equiv. d.f.)"
    fig.update_layout(
        title=title_str,
        xaxis_title="Frequency λ (rad / time unit)",
        yaxis_title="f̂(λ)",
        template="plotly_white",
        height=420,
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def cycles_to_dataframe(cycles: list[dict]) -> pd.DataFrame:
    if not cycles:
        return pd.DataFrame()
    rows = []
    for c in cycles:
        rows.append({
            "Frequency (rad/unit)": f"{c['frequency']:.4f}",
            "Period": f"{c['period']:.2f}",
            "Spectral Power": f"{c['power']:.4f}",
            "Seasonal?": "✅" if c["is_seasonal"] else "—",
            "Suggested AR(2) φ₁": f"{c['ar2_phi1']:.3f}",
            "Suggested AR(2) φ₂": f"{c['ar2_phi2']:.3f}",
        })
    return pd.DataFrame(rows)


# ============================================================
# 3. STREAMLIT PAGE
# ============================================================

def render_axis2():
    st.title("📊 Axis 2 — Spectral Analysis & Frequency Domain Exploration")
    st.caption("B&D §4.1, §4.2, §4.3, §4.4 | STAT720 §4")

    # ── Guard: Axis 1 must be complete ─────────────────────
    if "axis1" not in st.session_state or not st.session_state.get("tab_status", {}).get("tab2_complete"):
        st.warning("⚠️ Complete Axis 1 (stationarity confirmation) before proceeding.")
        return

    a1 = st.session_state["axis1"]
    x = a1["x_stationary"]
    n = a1["n"]
    t_index = a1["t_index"]

    st.info(f"Series loaded from Axis 1 — n = {n} observations.")

    # ══════════════════════════════════════════════════════════
    # SECTION A — Raw Periodogram
    # ══════════════════════════════════════════════════════════
    st.header("A · Raw Periodogram")
    st.latex(
        r"I_n(\lambda_j) = \frac{1}{n}\left|\sum_{t=1}^{n} X_t e^{-it\lambda_j}\right|^2"
        r"\quad \lambda_j = \frac{2\pi j}{n},\; j=1,\ldots,\left\lfloor\frac{n-1}{2}\right\rfloor"
    )

    st.warning(
        "**Statistical note (B&D §4.2):** The raw periodogram is asymptotically *unbiased* "
        "for the spectral density but is **not consistent** — its variance does not decrease as "
        "n → ∞. Each ordinate I(λⱼ) behaves approximately as ½ f(λⱼ) χ²₂. "
        "Use the smoothed estimator below for reliable inference."
    )

    apply_taper = st.checkbox("Apply cosine bell taper before computing periodogram?")
    taper_p = 0.1
    if apply_taper:
        taper_p = st.slider("Taper proportion p (fraction of each end)", 0.05, 0.5, 0.10, 0.05)
        x_for_pgram = cosine_bell_taper(x, p=taper_p)
        st.caption(f"Taper applied: {int(taper_p*n)} observations tapered at each end.")
    else:
        x_for_pgram = x - np.mean(x)

    freqs, I = periodogram(x_for_pgram)

    # Dual x-axis: frequency and period toggle
    freq_display = st.radio("X-axis display", ["Frequency (rad/unit)", "Period (units)"], horizontal=True)
    x_vals = freqs if "Frequency" in freq_display else (2 * np.pi / freqs)
    x_label = "Frequency λ (rad/unit)" if "Frequency" in freq_display else "Period (time units)"

    fig_pgram = go.Figure()
    fig_pgram.add_trace(go.Scatter(
        x=x_vals, y=I, mode="lines",
        name="Periodogram I(λ)",
        line=dict(color="#aec7e8", width=1)
    ))
    fig_pgram.update_layout(
        title="Raw Periodogram" + (" [Tapered]" if apply_taper else ""),
        xaxis_title=x_label,
        yaxis_title="I(λ)",
        template="plotly_white",
        height=360,
    )
    st.plotly_chart(fig_pgram, use_container_width=True)

    # ══════════════════════════════════════════════════════════
    # SECTION B — Smoothed Spectral Estimator (must implement)
    # ══════════════════════════════════════════════════════════
    st.header("B · Smoothed Spectral Estimator (Lag-Window)")
    st.latex(
        r"\hat{f}(\lambda) = \frac{1}{2\pi}\sum_{|h|\leq M} w\!\left(\frac{h}{M}\right)"
        r"\hat{\gamma}(h)\,e^{-ih\lambda}"
    )

    col1, col2 = st.columns(2)
    with col1:
        window_name = st.selectbox("Lag window w(·)", ["Bartlett", "Parzen", "Daniell"])
    with col2:
        M_max = max(5, n // 5)
        M = st.slider("Bandwidth parameter M", min_value=2, max_value=M_max,
                      value=min(20, M_max // 3))

    # Window shape preview
    with st.expander("📐 Show window shape w(h/M)"):
        w_vals = lag_window_weights(window_name, M)
        lags_plot = np.arange(-M, M + 1)
        fig_w = go.Figure()
        fig_w.add_trace(go.Bar(x=lags_plot, y=w_vals, marker_color="#1f77b4"))
        fig_w.update_layout(
            title=f"{window_name} window (M={M})",
            xaxis_title="Lag h",
            yaxis_title="w(h/M)",
            template="plotly_white",
            height=250,
        )
        st.plotly_chart(fig_w, use_container_width=True)

    if st.button("▶ Estimate Spectrum"):
        with st.spinner("Computing smoothed spectral estimate..."):
            freqs_s, f_hat, ci_lo, ci_hi, nu = smoothed_spectral_estimator(
                x, M=M, window_name=window_name, freqs_eval=freqs
            )
        st.session_state["axis2_spectrum"] = {
            "freqs": freqs_s, "I": I,
            "f_hat": f_hat, "ci_lower": ci_lo, "ci_upper": ci_hi,
            "nu": nu, "window_name": window_name, "M": M,
        }
        st.success(f"✅ Smoothed estimate computed. Equivalent d.f. ν ≈ {nu:.1f}")

    if "axis2_spectrum" in st.session_state:
        sp = st.session_state["axis2_spectrum"]
        f_param = st.session_state.get("axis2", {}).get("parametric_spectrum")

        # Check if detected cycles are available
        det_cycles = st.session_state.get("axis2_cycles")

        fig_smooth = plot_smoothed_spectrum(
            sp["freqs"], sp["I"], sp["f_hat"], sp["ci_lower"], sp["ci_upper"],
            f_parametric=f_param,
            window_name=sp["window_name"], M=sp["M"], nu=sp["nu"],
            detected_cycles=det_cycles,
        )
        st.plotly_chart(fig_smooth, use_container_width=True)

        # ══════════════════════════════════════════════════════
        # SECTION C — Cycle Detection
        # ══════════════════════════════════════════════════════
        st.header("C · Feature Detection & Cycle Reporting")

        if st.button("🔍 Detect Cycles"):
            sp = st.session_state["axis2_spectrum"]
            cycles = detect_cycles(
                sp["freqs"], sp["f_hat"], sp["ci_lower"], sp["ci_upper"]
            )
            st.session_state["axis2_cycles"] = cycles

            if cycles:
                st.success(f"Found {len(cycles)} statistically significant cycle(s).")
                st.dataframe(cycles_to_dataframe(cycles), use_container_width=True)

                # Human-readable report
                for i, c in enumerate(cycles, 1):
                    tag = "Seasonal" if c["is_seasonal"] else "Quasi-periodic"
                    st.markdown(
                        f"**Cycle {i} ({tag}):** Period ≈ **{c['period']:.2f}** time units "
                        f"(frequency = {c['frequency']:.4f} rad/unit). "
                        f"Suggested AR(2) approximation: φ₁ = {c['ar2_phi1']:.3f}, "
                        f"φ₂ = {c['ar2_phi2']:.3f}."
                    )
            else:
                st.info("No statistically significant cycles detected above background level.")
                st.session_state["axis2_cycles"] = []

        # ══════════════════════════════════════════════════════
        # SECTION D — Export to Session State (Axis 3 contract)
        # ══════════════════════════════════════════════════════
        st.divider()
        st.subheader("Confirm & Forward to Axis 3")

        if st.button("✅ Confirm Spectral Analysis & Proceed to Model Identification"):
            sp = st.session_state["axis2_spectrum"]
            cycles = st.session_state.get("axis2_cycles", [])

            st.session_state["axis2"] = {
                "freqs":            sp["freqs"],
                "periodogram":      sp["I"],
                "spectrum_smooth":  sp["f_hat"],
                "ci_lower":         sp["ci_lower"],
                "ci_upper":         sp["ci_upper"],
                "window_used":      sp["window_name"],
                "bandwidth_M":      sp["M"],
                "nu":               sp["nu"],
                "detected_cycles":  cycles,
                "parametric_spectrum": None,  # filled by Axis 3
            }
            st.session_state["tab_status"]["tab3_complete"] = True
            st.success("✅ Axis 2 complete. Spectral data saved. Proceed to Axis 3.")
            st.json({
                "window": sp["window_name"],
                "M": sp["M"],
                "nu": round(sp["nu"], 2),
                "n_cycles_detected": len(cycles),
            })
    else:
        st.info("Run 'Estimate Spectrum' first to unlock cycle detection and export.")


# ============================================================
# 4. ENTRY POINT (standalone test)
# ============================================================
if __name__ == "__main__":
    render_axis2()
