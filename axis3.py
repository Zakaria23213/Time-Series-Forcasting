"""
Axis 3: Time Domain Modeling & Identification
=============================================
All statistical functions implemented from scratch.
References: Brockwell & Davis (B&D) §3.2, §5.1, §5.2, §5.5
            
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from itertools import product as iproduct

# statsmodels SARIMAX is allowed for MLE (Kalman filter internals)
# We implement: ACF, PACF, AICc, pattern recognition ourselves
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False


# ============================================================
# 1. ACF / PACF (from scratch)
# ============================================================

def sample_acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Sample autocorrelation function rho_hat(h) = gamma_hat(h) / gamma_hat(0).
    (B&D §3.2.2)
    Returns array of shape (max_lag + 1,), rho_hat[0] = 1.
    """
    n = len(x)
    x_bar = np.mean(x)
    x_c = x - x_bar
    gamma0 = np.dot(x_c, x_c) / n
    if gamma0 == 0:
        return np.zeros(max_lag + 1)
    rho = np.zeros(max_lag + 1)
    rho[0] = 1.0
    for h in range(1, max_lag + 1):
        rho[h] = np.dot(x_c[: n - h], x_c[h:]) / (n * gamma0)
    return rho


def sample_pacf_durbin_levinson(x: np.ndarray, max_lag: int) -> np.ndarray:
    """
    Sample PACF via the Durbin-Levinson algorithm (B&D §3.2.3, §5.1).

    phi_hh is the last component of:
        phi_h = Gamma_h^{-1} * gamma_h
    computed recursively without explicit matrix inversion.

    Durbin-Levinson recursion:
        phi_{h,h} = [rho(h) - sum_{j=1}^{h-1} phi_{h-1,j} * rho(h-j)] / v_{h-1}
        phi_{h,j} = phi_{h-1,j} - phi_{h,h} * phi_{h-1,h-j}   j=1,...,h-1
        v_h       = v_{h-1} * (1 - phi_{h,h}^2)
    where v_0 = 1 (normalised by gamma(0)).

    Returns array of shape (max_lag + 1,), pacf[0] = 1.
    """
    rho = sample_acf(x, max_lag)
    pacf = np.zeros(max_lag + 1)
    pacf[0] = 1.0

    if max_lag == 0:
        return pacf

    # phi[j] stores phi_{h,j} for j=1..h (1-indexed, 0-padded)
    phi = np.zeros(max_lag + 1)
    phi[1] = rho[1]
    pacf[1] = rho[1]
    v = 1.0 - rho[1] ** 2  # v_1 = 1 - phi_{1,1}^2

    for h in range(2, max_lag + 1):
        # numerator: rho(h) - sum_{j=1}^{h-1} phi_{h-1,j} * rho(h-j)
        num = rho[h] - np.sum(phi[1:h] * rho[h - 1 : 0 : -1])
        phi_hh = num / v if v > 1e-14 else 0.0
        pacf[h] = phi_hh

        # Update phi vector (must use old phi values, so copy first)
        phi_old = phi.copy()
        for j in range(1, h):
            phi[j] = phi_old[j] - phi_hh * phi_old[h - j]
        phi[h] = phi_hh

        v = v * (1.0 - phi_hh ** 2)
        if v <= 0:
            v = 1e-14

    return pacf


def acf_ci_bound(n: int) -> float:
    """95% asymptotic bound for ACF/PACF under null of white noise: ±1.96/sqrt(n)."""
    return 1.96 / np.sqrt(n)


# ============================================================
# 2. BOX-JENKINS PATTERN RECOGNITION (from scratch)
# ============================================================

def suggest_model_from_acf_pacf(
    acf: np.ndarray,
    pacf: np.ndarray,
    n: int,
    max_lag: int = 20,
) -> dict:
    """
    Classical Box-Jenkins ACF/PACF identification rules (B&D §5.1, homework Axis 3).

    Rules:
      - ACF cuts off after q, PACF tails off  → MA(q)
      - PACF cuts off after p, ACF tails off  → AR(p)
      - Both tail off                          → ARMA(p,q) small p,q (grid search)
      - ACF alternating or sinusoidal decay   → AR(2) or ARMA

    "Cuts off" = significant at lag h, negligible beyond.
    "Tails off" = gradual decay, multiple significant lags.

    Returns dict with:
      suggestion      : str  human-readable suggestion
      model_type      : str  'AR' | 'MA' | 'ARMA' | 'WN'
      p_suggestion    : int
      q_suggestion    : int
      pattern_detected: str
    """
    bound = acf_ci_bound(n)

    # Find last significant lag in ACF and PACF
    def last_significant(arr, bound, max_h=max_lag):
        last = 0
        for h in range(1, min(max_h + 1, len(arr))):
            if abs(arr[h]) > bound:
                last = h
        return last

    def n_significant(arr, bound, max_h=max_lag):
        return sum(1 for h in range(1, min(max_h + 1, len(arr))) if abs(arr[h]) > bound)

    acf_last  = last_significant(acf, bound)
    pacf_last = last_significant(pacf, bound)
    acf_nsig  = n_significant(acf, bound)
    pacf_nsig = n_significant(pacf, bound)

    # Check for white noise
    if acf_nsig == 0 and pacf_nsig == 0:
        return {
            "suggestion": "Series appears to be white noise. No model needed.",
            "model_type": "WN",
            "p_suggestion": 0,
            "q_suggestion": 0,
            "pattern_detected": "No significant ACF or PACF values.",
        }

    # Define "cuts off" vs "tails off"
    # Cuts off = ≤ 3 significant lags and they are the first consecutive ones
    def cuts_off(arr, bound, max_h=max_lag):
        """
        True if arr cuts off: significant lags are confined to an early block
        with at most 1 isolated stray lag allowed (sampling artifact).
        Returns (cuts_off: bool, cutoff_lag: int).
        """
        sig_lags = [h for h in range(1, min(max_h + 1, len(arr))) if abs(arr[h]) > bound]
        if len(sig_lags) == 0:
            return True, 0

        # Find the first gap after the initial significant block
        cutoff_lag = 0
        for h in range(1, min(max_h + 1, len(arr))):
            if abs(arr[h]) > bound:
                cutoff_lag = h
            else:
                rest_sig = [k for k in range(h + 1, min(max_h + 1, len(arr)))
                            if abs(arr[k]) > bound]
                # Allow at most 1 stray significant lag beyond cutoff
                if len(rest_sig) <= 1:
                    return True, cutoff_lag
                break
        return False, cutoff_lag

    acf_cuts, acf_cutoff  = cuts_off(acf, bound)
    pacf_cuts, pacf_cutoff = cuts_off(pacf, bound)

    acf_tails  = not acf_cuts  and acf_nsig >= 3
    pacf_tails = not pacf_cuts and pacf_nsig >= 3

    # --- Decision rules ---

    # MA(q): ACF cuts off at q, PACF tails off
    if acf_cuts and not pacf_cuts and acf_cutoff >= 1:
        q = acf_cutoff
        pattern = (
            f"ACF significant at lag(s) 1–{q}, then cuts off. "
            f"PACF tails off ({pacf_nsig} significant lags). "
            f"→ MA({q}) pattern."
        )
        return {
            "suggestion": f"MA({q})",
            "model_type": "MA",
            "p_suggestion": 0,
            "q_suggestion": q,
            "pattern_detected": pattern,
        }

    # AR(p): PACF cuts off at p, ACF tails off
    if pacf_cuts and not acf_cuts and pacf_cutoff >= 1:
        p = pacf_cutoff
        pattern = (
            f"PACF significant at lag(s) 1–{p}, then cuts off. "
            f"ACF tails off ({acf_nsig} significant lags). "
            f"→ AR({p}) pattern."
        )
        return {
            "suggestion": f"AR({p})",
            "model_type": "AR",
            "p_suggestion": p,
            "q_suggestion": 0,
            "pattern_detected": pattern,
        }

    # Both tail off → ARMA, start with small orders
    if acf_tails and pacf_tails:
        # Suggest ARMA(1,1) as starting point
        pattern = (
            f"Both ACF ({acf_nsig} significant lags, last={acf_last}) "
            f"and PACF ({pacf_nsig} significant lags, last={pacf_last}) "
            f"tail off gradually. → ARMA(p,q) with small p,q. "
            f"Use AICc grid search to determine exact orders."
        )
        return {
            "suggestion": "ARMA(p,q) — run AICc grid search",
            "model_type": "ARMA",
            "p_suggestion": min(2, pacf_last),
            "q_suggestion": min(2, acf_last),
            "pattern_detected": pattern,
        }

    # Mixed / ambiguous
    pattern = (
        f"ACF: {acf_nsig} sig. lags (last={acf_last}), "
        f"PACF: {pacf_nsig} sig. lags (last={pacf_last}). "
        f"Pattern ambiguous — proceed with AICc grid search."
    )
    return {
        "suggestion": "ARMA(p,q) — ambiguous, use grid search",
        "model_type": "ARMA",
        "p_suggestion": min(2, pacf_last),
        "q_suggestion": min(2, acf_last),
        "pattern_detected": pattern,
    }


# ============================================================
# 3. AICc GRID SEARCH (from scratch, MLE via statsmodels)
# ============================================================

def compute_aicc(log_lik: float, k: int, n: int) -> float:
    """
    Corrected Akaike Information Criterion (B&D §5.5.2, homework eq. 7).
    AICc = -2*ln(L) + 2*k + 2*k*(k+1)/(n-k-1)
    k = number of estimated parameters (p + q + P + Q + 1 for sigma^2)
    """
    if n - k - 1 <= 0:
        return np.inf
    return -2.0 * log_lik + 2.0 * k + 2.0 * k * (k + 1) / (n - k - 1)


def compute_bic(log_lik: float, k: int, n: int) -> float:
    """BIC = -2*ln(L) + k*ln(n)"""
    return -2.0 * log_lik + k * np.log(n)


def fit_single_model(
    x: np.ndarray,
    order: tuple,
    seasonal_order: tuple = (0, 0, 0, 0),
) -> dict | None:
    """
    Fit a single ARIMA/SARIMA model via MLE using statsmodels SARIMAX.
    (MLE via Kalman filter is explicitly allowed per teacher instructions.)

    Parameters
    ----------
    x            : stationary series (already differenced in Axis 1)
    order        : (p, d, q)  — d should be 0 since Axis 1 already differenced
    seasonal_order: (P, D, Q, s)

    Returns dict with log_lik, aicc, bic, k, params, se, fitted_model
    or None if fitting fails.
    """
    if not STATSMODELS_AVAILABLE:
        return None

    p, d, q = order
    P, D, Q, s = seasonal_order
    k = p + q + P + Q + 1  # +1 for sigma^2

    try:
        model = SARIMAX(
            x,
            order=(p, d, q),
            seasonal_order=(P, D, Q, s) if s > 0 else (0, 0, 0, 0),
            trend="n",
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        result = model.fit(disp=False, method="lbfgs", maxiter=200)
        log_lik = result.llf
        n = len(x)
        aicc = compute_aicc(log_lik, k, n)
        bic  = compute_bic(log_lik, k, n)

        # Extract AR/MA parameters
        param_dict = dict(zip(result.param_names, result.params))
        phi   = np.array([param_dict.get(f"ar.L{j}", 0.0)
                          for j in range(1, p + 1)]) if p > 0 else np.array([])
        theta = np.array([param_dict.get(f"ma.L{j}", 0.0)
                          for j in range(1, q + 1)]) if q > 0 else np.array([])
        sigma2 = param_dict.get("sigma2", np.nan)

        return {
            "order": order,
            "seasonal_order": seasonal_order,
            "log_lik": float(log_lik),
            "aicc": float(aicc),
            "bic": float(bic),
            "k": k,
            "phi": phi,
            "theta": theta,
            "sigma2": float(sigma2),
            "fitted_model": result,
            "params_raw": dict(zip(result.param_names, result.params)),
            "bse_raw":    dict(zip(result.param_names, result.bse)),
            "converged": result.mle_retvals.get("converged", True) if hasattr(result, 'mle_retvals') else True,
        }
    except Exception:
        return None


def aicc_grid_search(
    x: np.ndarray,
    max_p: int = 3,
    max_q: int = 3,
    max_P: int = 1,
    max_Q: int = 1,
    s: int = 0,
    d: int = 0,
    D: int = 0,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Grid search over ARMA(p,q) x SARIMA(P,D,Q,s) orders, ranked by AICc.
    (B&D §5.5.2, homework eq. 7)

    Returns DataFrame with top_n models sorted by AICc ascending.
    """
    results = []
    orders = list(iproduct(
        range(0, max_p + 1),
        range(0, max_q + 1),
        range(0, max_P + 1),
        range(0, max_Q + 1),
    ))

    progress = st.progress(0.0, text="Running AICc grid search...")
    n_total = len(orders)

    for i, (p, q, P, Q) in enumerate(orders):
        if p == 0 and q == 0 and P == 0 and Q == 0:
            progress.progress((i + 1) / n_total)
            continue
        res = fit_single_model(
            x,
            order=(p, d, q),
            seasonal_order=(P, D, Q, s),
        )
        if res is not None and np.isfinite(res["aicc"]):
            results.append(res)
        progress.progress((i + 1) / n_total, text=f"Fitting ARIMA({p},{d},{q})×({P},{D},{Q}){s}…")

    progress.empty()

    if not results:
        return pd.DataFrame()

    results.sort(key=lambda r: r["aicc"])
    results = results[:top_n]

    rows = []
    for rank, r in enumerate(results, 1):
        p, d, q = r["order"]
        P, D, Q, s_ = r["seasonal_order"]
        model_str = f"ARIMA({p},{d},{q})"
        if s_ > 0:
            model_str += f"×({P},{D},{Q}){s_}"
        rows.append({
            "Rank": rank,
            "Model": model_str,
            "AICc": round(r["aicc"], 3),
            "BIC": round(r["bic"], 3),
            "Log-Likelihood": round(r["log_lik"], 3),
            "k": r["k"],
            "_result": r,  # hidden column for downstream use
        })

    return pd.DataFrame(rows)


def build_param_table(result: dict) -> pd.DataFrame:
    """
    Build the classical parameter summary table from a fitted model result.
    Columns: Parameter, Estimate, SE, t-stat, p-value
    """
    from scipy.stats import norm as scipy_norm
    rows = []
    for name, est in result["params_raw"].items():
        se = result["bse_raw"].get(name, np.nan)
        if se > 0 and np.isfinite(se):
            t_stat = est / se
            p_val = 2 * (1 - scipy_norm.cdf(abs(t_stat)))
        else:
            t_stat = np.nan
            p_val = np.nan
        rows.append({
            "Parameter": name,
            "Estimate": round(float(est), 5),
            "Std Error": round(float(se), 5) if np.isfinite(se) else "—",
            "t-statistic": round(float(t_stat), 3) if np.isfinite(t_stat) else "—",
            "p-value": round(float(p_val), 4) if np.isfinite(p_val) else "—",
        })
    return pd.DataFrame(rows)


# ============================================================
# 4. PSI-WEIGHT RECURSION (from scratch — mandatory)
# ============================================================

def compute_psi_weights(phi: np.ndarray, theta: np.ndarray, h_max: int) -> np.ndarray:
    """
    Recursively compute ψ-weights of the MA(∞) representation of ARMA(p,q).
    (B&D §3.3, homework Axis 5, eq. 17)

    Recurrence:
        psi_0 = 1
        psi_j = theta_j + sum_{k=1}^{min(p,j)} phi_k * psi_{j-k},   j >= 1
    with convention theta_j = 0 for j > q.

    Parameters
    ----------
    phi   : AR coefficients [phi_1, ..., phi_p]
    theta : MA coefficients [theta_1, ..., theta_q]
    h_max : number of psi weights to compute (psi_0, ..., psi_{h_max})

    Returns array of shape (h_max + 1,).
    """
    p = len(phi)
    q = len(theta)
    psi = np.zeros(h_max + 1)
    psi[0] = 1.0

    for j in range(1, h_max + 1):
        # theta_j term (0 if j > q)
        theta_j = theta[j - 1] if j <= q else 0.0
        # AR sum
        ar_sum = sum(phi[k - 1] * psi[j - k] for k in range(1, min(p, j) + 1))
        psi[j] = theta_j + ar_sum

    return psi


# ============================================================
# 5. PLOTTING HELPERS
# ============================================================

def plot_acf_pacf(acf_vals, pacf_vals, n, max_lag, title_prefix=""):
    bound = acf_ci_bound(n)
    lags = np.arange(0, max_lag + 1)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"{title_prefix}Sample ACF",
            f"{title_prefix}Sample PACF",
        )
    )

    for col, vals, label in [(1, acf_vals, "ACF"), (2, pacf_vals, "PACF")]:
        # Bars
        colors = ["#d62728" if abs(v) > bound else "#1f77b4" for v in vals]
        fig.add_trace(
            go.Bar(x=lags, y=vals, marker_color=colors, name=label, showlegend=False),
            row=1, col=col,
        )
        # Confidence bounds
        for sign in [1, -1]:
            fig.add_hline(
                y=sign * bound, line_dash="dash", line_color="red",
                row=1, col=col, line_width=1,
            )
        # Zero line
        fig.add_hline(y=0, line_color="black", line_width=0.5, row=1, col=col)

    fig.update_layout(
        height=350,
        template="plotly_white",
        title_text=f"ACF / PACF  (±{bound:.3f} 95% bound, n={n})",
    )
    fig.update_xaxes(title_text="Lag h")
    return fig


# ============================================================
# 6. STREAMLIT PAGE
# ============================================================

def render_axis3():
    st.title("🔬 Axis 3 — Time Domain Modeling & Identification")
    st.caption("B&D §3.2, §5.1, §5.2, §5.5 | STAT720 §5, §6")

    # ── Guard ──────────────────────────────────────────────
    if "axis1" not in st.session_state or not st.session_state.get("tab_status", {}).get("tab2_complete"):
        st.warning("⚠️ Complete Axis 1 first.")
        return

    a1 = st.session_state["axis1"]
    x  = a1["x_stationary"]
    n  = a1["n"]
    d  = a1["transformations"]["diff_d"]
    D  = a1["transformations"]["diff_D"]
    s  = a1["transformations"]["diff_s"]

    # Spectral suggestions from Axis 2
    a2_cycles = (st.session_state.get("axis2") or {}).get("detected_cycles", [])

    st.info(f"Series from Axis 1: n = {n} observations.")

    # ══════════════════════════════════════════════════════
    # SECTION A — ACF / PACF Diagnostic Pair
    # ══════════════════════════════════════════════════════
    st.header("A · Sample ACF & PACF")
    st.latex(
        r"\hat{\rho}(h) = \frac{\hat{\gamma}(h)}{\hat{\gamma}(0)}"
        r"\qquad \hat{\alpha}(h) = \hat{\phi}_{hh} \text{ (Durbin-Levinson)}"
        r"\qquad \text{Bounds: } \pm \frac{1.96}{\sqrt{n}}"
    )

    max_lag = st.slider("Maximum lag", min_value=10, max_value=min(60, n // 3), value=min(30, n // 4))

    acf_vals  = sample_acf(x, max_lag)
    pacf_vals = sample_pacf_durbin_levinson(x, max_lag)

    fig_ap = plot_acf_pacf(acf_vals, pacf_vals, n, max_lag)
    st.plotly_chart(fig_ap, use_container_width=True)

    # ── Hover info
    with st.expander("📋 ACF / PACF values table"):
        df_ap = pd.DataFrame({
            "Lag": np.arange(0, max_lag + 1),
            "ACF ρ̂(h)":  np.round(acf_vals,  4),
            "PACF α̂(h)": np.round(pacf_vals, 4),
        })
        st.dataframe(df_ap, use_container_width=True)

    # ══════════════════════════════════════════════════════
    # SECTION B — Automated Model Identification
    # ══════════════════════════════════════════════════════
    st.header("B · Automated Model Identification")

    col1, col2 = st.columns(2)

    # --- Time Domain Suggestion ---
    with col1:
        st.subheader("Time Domain (ACF/PACF rules)")
        if st.button("▶ Suggest from ACF/PACF"):
            suggestion = suggest_model_from_acf_pacf(acf_vals, pacf_vals, n, max_lag)
            st.session_state["axis3_td_suggestion"] = suggestion

        if "axis3_td_suggestion" in st.session_state:
            sg = st.session_state["axis3_td_suggestion"]
            st.success(f"**Suggestion:** {sg['suggestion']}")
            st.markdown(f"*Pattern detected:* {sg['pattern_detected']}")

    # --- Frequency Domain Suggestion ---
    with col2:
        st.subheader("Frequency Domain (from Axis 2)")
        if a2_cycles:
            for c in a2_cycles[:3]:
                if c["is_seasonal"]:
                    st.info(
                        f"📈 Spectral peak at period ≈ **{c['period']:.1f}** "
                        f"→ Seasonal component with s={round(c['period'])}. "
                        f"Suggest SARIMA seasonal factor."
                    )
                else:
                    st.info(
                        f"📈 Spectral peak at period ≈ **{c['period']:.1f}** "
                        f"→ AR(2) approximation: φ₁ = {c['ar2_phi1']:.3f}, "
                        f"φ₂ = {c['ar2_phi2']:.3f}."
                    )
        else:
            st.caption("No Axis 2 cycle data. Run spectral analysis first for frequency-domain suggestions.")

    # ══════════════════════════════════════════════════════
    # SECTION C — AICc Grid Search
    # ══════════════════════════════════════════════════════
    st.header("C · AICc Grid Search")
    st.latex(
        r"\text{AICc} = -2\ln(\hat{L}) + 2k + \frac{2k(k+1)}{n-k-1}"
        r"\qquad k = p + q + P + Q + 1"
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a: max_p = st.number_input("Max p", 0, 6, 3, 1)
    with col_b: max_q = st.number_input("Max q", 0, 6, 3, 1)
    with col_c: max_P = st.number_input("Max P (seasonal)", 0, 2, 1, 1)
    with col_d: max_Q = st.number_input("Max Q (seasonal)", 0, 2, 1, 1)

    s_val = int(s) if s and s > 1 else 0
    if s_val > 1:
        st.caption(f"Seasonal period s = {s_val} (from Axis 1 differencing).")
    else:
        s_val = st.number_input("Seasonal period s (0 = none)", 0, 52, 0, 1)

    if st.button("▶ Run AICc Grid Search"):
        if not STATSMODELS_AVAILABLE:
            st.error("statsmodels not available. Install with: pip install statsmodels")
        else:
            with st.spinner("Fitting models..."):
                df_grid = aicc_grid_search(
                    x, max_p=int(max_p), max_q=int(max_q),
                    max_P=int(max_P), max_Q=int(max_Q),
                    s=s_val, d=0, D=0, top_n=10,
                )
            if df_grid.empty:
                st.error("No models converged. Try different order ranges.")
            else:
                st.session_state["axis3_grid"] = df_grid
                st.success(f"✅ Grid search complete. Top model: **{df_grid.iloc[0]['Model']}** (AICc = {df_grid.iloc[0]['AICc']})")

    if "axis3_grid" in st.session_state:
        df_grid = st.session_state["axis3_grid"]

        # Display without hidden column
        st.dataframe(df_grid.drop(columns=["_result"]), use_container_width=True)

        # ══════════════════════════════════════════════════
        # SECTION D — Model Selection & Final Fit
        # ══════════════════════════════════════════════════
        st.header("D · Select & Fit Model")

        model_choices = df_grid["Model"].tolist()
        selected_model = st.selectbox("Select model to fit", model_choices)

        # Spectral comparison button
        col_fit, col_spec = st.columns([1, 1])

        with col_fit:
            if st.button("▶ Fit Selected Model"):
                row = df_grid[df_grid["Model"] == selected_model].iloc[0]
                result = row["_result"]
                st.session_state["axis3_fitted"] = result
                st.success(f"✅ Model {selected_model} fitted.")

        with col_spec:
            if st.button("📊 Show Spectrum (send to Axis 2)") and "axis3_fitted" in st.session_state:
                from axis2 import arma_spectral_density
                r = st.session_state["axis3_fitted"]
                if "axis2" in st.session_state:
                    freqs = st.session_state["axis2"]["freqs"]
                    f_param = arma_spectral_density(r["phi"], r["theta"], r["sigma2"], freqs)
                    st.session_state["axis2"]["parametric_spectrum"] = f_param
                    st.success("Parametric spectrum sent to Axis 2. Refresh Axis 2 to see the overlay.")
                else:
                    st.warning("Run Axis 2 first.")

        if "axis3_fitted" in st.session_state:
            r = st.session_state["axis3_fitted"]
            p, d_fit, q = r["order"]
            P, D_fit, Q, s_fit = r["seasonal_order"]

            st.subheader("Parameter Summary Table")
            param_df = build_param_table(r)
            st.dataframe(param_df, use_container_width=True)

            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Log-Likelihood", f"{r['log_lik']:.3f}")
            col_m2.metric("AICc",           f"{r['aicc']:.3f}")
            col_m3.metric("σ̂²",            f"{r['sigma2']:.5f}")

            # ψ-weights preview
            with st.expander("ψ-weights preview (MA∞ representation)"):
                psi = compute_psi_weights(r["phi"], r["theta"], h_max=20)
                st.latex(r"\psi_0=1, \quad \psi_j = \theta_j + \sum_{k=1}^{\min(p,j)} \phi_k \psi_{j-k}")
                psi_df = pd.DataFrame({"j": np.arange(len(psi)), "ψⱼ": np.round(psi, 5)})
                st.dataframe(psi_df.T, use_container_width=True)

            # ══════════════════════════════════════════════
            # EXPORT TO SESSION STATE
            # ══════════════════════════════════════════════
            st.divider()
            st.subheader("Confirm & Forward to Axis 4")

            if st.button("✅ Confirm Model & Proceed to Validation"):
                fitted_model = r["fitted_model"]
                resid_raw    = np.array(fitted_model.resid)
                sigma_hat    = np.sqrt(r["sigma2"]) if r["sigma2"] > 0 else 1.0
                resid_std    = resid_raw / sigma_hat

                psi = compute_psi_weights(r["phi"], r["theta"], h_max=50)

                st.session_state["axis3"] = {
                    "model_order":  {"p": p, "d": d_fit, "q": q, "P": P, "D": D_fit, "Q": Q, "s": s_fit},
                    "fitted_model": fitted_model,
                    "params": {
                        "phi":    r["phi"],
                        "theta":  r["theta"],
                        "sigma2": r["sigma2"],
                    },
                    "param_table":     param_df,
                    "log_likelihood":  r["log_lik"],
                    "aicc":            r["aicc"],
                    "bic":             r["bic"],
                    "residuals":       resid_std,
                    "residuals_raw":   resid_raw,
                    "psi_weights":     psi,
                    "acf_pacf_suggestion": st.session_state.get("axis3_td_suggestion", {}).get("pattern_detected", ""),
                    "spectral_suggestion": str(a2_cycles[:2]) if a2_cycles else "",
                }
                st.session_state["tab_status"]["tab4_complete"] = True
                st.success(f"✅ Axis 3 complete. Model confirmed: {selected_model}. Proceed to Axis 4.")
                st.json({
                    "model": selected_model,
                    "aicc": r["aicc"],
                    "log_lik": r["log_lik"],
                    "n_residuals": len(resid_std),
                })


# ============================================================
# 7. ENTRY POINT
# ============================================================
if __name__ == "__main__":
    render_axis3()