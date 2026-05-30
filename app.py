"""
Time Series Analysis — Group Project
======================================
Main application integrator.
Wires Axes 1-5 into a single 6-tab Box-Jenkins wizard with tab locking.

Run with:
    streamlit run app.py

References: Brockwell & Davis (B&D) §1-6, §9
"""

import streamlit as st

# ── Page config (must be first Streamlit call) ───────────────
st.set_page_config(
    page_title="Time Series Analysis — Box-Jenkins Pipeline",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Axis imports ─────────────────────────────────────────────
from axis1 import render_axis1
from axis2 import render_axis2
from axis3 import render_axis3
from axis4 import render_axis4
from axis5 import render_axis5


# ============================================================
# SESSION STATE INITIALISATION
# ============================================================

def init_session_state():
    if "tab_status" not in st.session_state:
        st.session_state["tab_status"] = {
            "tab1_complete": False,
            "tab2_complete": False,
            "tab3_complete": False,
            "tab4_complete": False,
            "tab5_complete": False,
        }
    if "active_tab" not in st.session_state:
        st.session_state["active_tab"] = 0


# ============================================================
# SIDEBAR — Pipeline Status Panel
# ============================================================

def render_sidebar():
    st.sidebar.title("📈 Box-Jenkins Pipeline")
    st.sidebar.caption("Time Series Analysis — Group Project")
    st.sidebar.divider()

    ts = st.session_state.get("tab_status", {})

    steps = [
        ("Tab 1", "Data Load & Explore",       ts.get("tab1_complete", False)),
        ("Tab 2", "Transform to Stationarity", ts.get("tab2_complete", False)),
        ("Tab 3", "Spectral Analysis",          ts.get("tab3_complete", False)),
        ("Tab 4", "Model Identification",       ts.get("tab4_complete", False)),
        ("Tab 5", "Model Validation",           ts.get("tab5_complete", False)),
        ("Tab 6", "Forecasting",                ts.get("tab5_complete", False)),
    ]

    st.sidebar.subheader("Pipeline Progress")
    for tab_label, title, done in steps:
        icon  = "✅" if done else "⏳"
        color = "#2ca02c" if done else "#888888"
        st.sidebar.markdown(
            f"<span style='color:{color}'>{icon} **{tab_label}** — {title}</span>",
            unsafe_allow_html=True,
        )

    st.sidebar.divider()
    n_done = sum(1 for _, _, done in steps if done)
    st.sidebar.progress(n_done / len(steps), text=f"{n_done}/{len(steps)} steps complete")
    st.sidebar.divider()

    with st.sidebar.expander("🔍 Session State Summary"):
        a1 = st.session_state.get("axis1", {})
        a3 = st.session_state.get("axis3", {})
        a4 = st.session_state.get("axis4", {})
        a5 = st.session_state.get("axis5", {})

        if a1:
            st.markdown(f"**Series:** n = {a1.get('n', '—')}")
            tf = a1.get("transformations", {})
            st.markdown(
                f"**Transforms:** Box-Cox={'✅' if tf.get('box_cox_applied') else '—'} "
                f"| d={tf.get('diff_d',0)} D={tf.get('diff_D',0)} s={tf.get('diff_s',0)}"
            )
        if a3:
            mo = a3.get("model_order", {})
            model_str = (
                f"ARIMA({mo.get('p','?')},{mo.get('d','?')},{mo.get('q','?')})"
                + (f"×({mo.get('P','?')},{mo.get('D','?')},{mo.get('Q','?')}){mo.get('s','?')}"
                   if mo.get('s', 0) > 0 else "")
            )
            st.markdown(f"**Model:** {model_str}")
            if a3.get('aicc'):
                st.markdown(f"**AICc:** {a3['aicc']:.3f}")
        if a4:
            st.markdown(
                f"**Validation:** {'✅ PASS' if a4.get('model_is_adequate') else '❌ FAIL'}"
            )
        if a5:
            st.markdown(f"**Forecast horizon:** h = {a5.get('horizon', '—')}")

    st.sidebar.divider()

    if st.sidebar.button("🔄 Reset Pipeline", type="secondary"):
        keys_to_clear = [
            "axis1", "axis2", "axis3", "axis4", "axis5",
            "tab_status", "active_tab",
            "adf_result", "bc_lam",
            "axis2_spectrum", "axis2_cycles",
            "axis3_td_suggestion", "axis3_grid", "axis3_fitted",
            "axis4_results",
        ]
        for k in keys_to_clear:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()


# ============================================================
# TAB LOCK HELPER
# ============================================================

def tab_locked_warning(required_tab: str, required_label: str):
    st.markdown(
        f"""
        <div style='
            background:#fff3cd;
            border:1px solid #ffc107;
            border-radius:8px;
            padding:24px;
            text-align:center;
            margin-top:40px;
        '>
            <h3 style='color:#856404'>🔒 Tab Locked</h3>
            <p style='color:#856404'>
                Complete <b>{required_label}</b> and click the
                <b>Confirm & Proceed</b> button to unlock this tab.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# MAIN APP
# ============================================================

def main():
    init_session_state()
    render_sidebar()

    ts = st.session_state.get("tab_status", {})

    # ── Page header ─────────────────────────────────────────
    st.markdown(
        """
        <div style='
            background: linear-gradient(135deg, #1f4e79 0%, #2e75b6 100%);
            padding: 24px 32px;
            border-radius: 10px;
            margin-bottom: 24px;
        '>
            <h1 style='color:white; margin:0; font-size:1.8rem'>
                📈 Time Series Analysis — Box-Jenkins Pipeline
            </h1>
            <p style='color:#cce5ff; margin:6px 0 0 0; font-size:0.95rem'>
                Brockwell &amp; Davis · STAT720 · ENSM 2026
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_labels = [
        "📁 1 · Data Load",
        "🔄 2 · Stationarity",
        "📊 3 · Spectral",
        "🔬 4 · Model ID",
        "🔍 5 · Validation",
        "🔮 6 · Forecast",
    ]

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(tab_labels)

    # ── Tab 1 — Data Load & Explore (always unlocked) ────────
    with tab1:
        render_axis1()

    # ── Tab 2 — Transform to Stationarity ────────────────────
    # NOTE: Axis 1 handles both Tab 1 (data load) and Tab 2
    # (stationarity) in a single scrollable page. Tab 2 here
    # simply directs the user back to Tab 1 to complete the
    # stationarity section and click "Confirm & Proceed".
    with tab2:
        if not ts.get("tab1_complete", False):
            tab_locked_warning("Tab 1", "Data Load & Explore (Tab 1)")
        else:
            st.info(
                "ℹ️ Stationarity transformations are handled inside **Tab 1**. "
                "Scroll down in Tab 1 to the **Tab 2 · Transform to Stationarity** "
                "section, run the ADF test, and click **✅ Confirm & Proceed** "
                "to unlock Tab 3."
            )
            st.markdown("---")
            # Show current stationarity status
            a1 = st.session_state.get("axis1", {})
            if a1:
                adf = a1.get("adf_result", {})
                tf  = a1.get("transformations", {})
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Series length n", a1.get("n", "—"))
                col2.metric("ADF stationary", "✅ Yes" if adf.get("is_stationary") else "❌ No")
                col3.metric("Box-Cox applied", "✅ Yes" if tf.get("box_cox_applied") else "—")
                col4.metric(
                    "Differencing",
                    f"d={tf.get('diff_d',0)}, D={tf.get('diff_D',0)}, s={tf.get('diff_s',0)}"
                )
                if ts.get("tab2_complete"):
                    st.success("✅ Stationarity confirmed. Tab 3 is unlocked.")

    # ── Tab 3 — Spectral Analysis ─────────────────────────────
    with tab3:
        if not ts.get("tab2_complete", False):
            tab_locked_warning(
                "Tab 2",
                "Transform to Stationarity — confirm stationarity in Tab 1 to unlock"
            )
        else:
            render_axis2()

    # ── Tab 4 — Model Identification ──────────────────────────
    with tab4:
        if not ts.get("tab3_complete", False):
            tab_locked_warning(
                "Tab 3",
                "Spectral Analysis (Tab 3) — confirm spectral analysis to unlock"
            )
        else:
            render_axis3()

    # ── Tab 5 — Model Validation ──────────────────────────────
    with tab5:
        if not ts.get("tab4_complete", False):
            tab_locked_warning(
                "Tab 4",
                "Model Identification (Tab 4) — confirm a fitted model to unlock"
            )
        else:
            render_axis4()

    # ── Tab 6 — Forecasting (locked until validation passes) ──
    with tab6:
        if not ts.get("tab5_complete", False):
            adequate = st.session_state.get("axis4", {}).get("model_is_adequate", False)
            if ts.get("tab4_complete", False) and not adequate:
                st.markdown(
                    """
                    <div style='
                        background:#f8d7da;
                        border:1px solid #f5c6cb;
                        border-radius:8px;
                        padding:24px;
                        text-align:center;
                        margin-top:40px;
                    '>
                        <h3 style='color:#721c24'>❌ Forecasting Disabled</h3>
                        <p style='color:#721c24'>
                            The fitted model <b>failed Axis 4 validation</b>.<br>
                            Return to <b>Tab 4</b>, select a different model,
                            and re-run diagnostics until the model passes.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                tab_locked_warning(
                    "Tab 5",
                    "Model Validation (Tab 5) — model must pass all diagnostics to unlock"
                )
        else:
            render_axis5()


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    main()