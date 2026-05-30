"""
HireSense AI — Fairness Report Page
"""
import streamlit as st
import pandas as pd


def render():
    st.title("⚖️ Fairness & Bias Report")
    st.markdown("Demographic parity analysis using Fairlearn — detect and flag potential hiring bias.")
    st.divider()

    cd = st.session_state.get("candidate_data", {})

    tab1, tab2 = st.tabs(["👤 Current Candidate", "📊 Population-Level Analysis"])

    # ── Tab 1: Single candidate fairness check ──────────────────────────────
    with tab1:
        st.subheader("Candidate Fairness Profile")
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female", "Non-binary", "Prefer not to say"],
                index=["Male", "Female", "Non-binary", "Prefer not to say"].index(
                    cd.get("gender", "Male")
                ) if cd.get("gender") in ["Male", "Female", "Non-binary", "Prefer not to say"] else 0
            )
        with col2:
            age_group = st.selectbox(
                "Age Group",
                ["18-25", "26-35", "36-45", "46+"],
                index=["18-25", "26-35", "36-45", "46+"].index(
                    cd.get("age_group", "26-35")
                ) if cd.get("age_group") in ["18-25", "26-35", "36-45", "46+"] else 1
            )
        with col3:
            hire_prob = st.number_input(
                "Hire Probability",
                min_value=0.0, max_value=1.0,
                value=float(cd.get("hire_probability", 0.5)),
                step=0.01,
                format="%.2f"
            )

        if st.button("⚖️ Run Fairness Check", use_container_width=True, type="primary"):
            with st.spinner("Analyzing fairness..."):
                try:
                    from ml.fairness.fairness_analyzer import (
                        single_candidate_fairness_flag,
                        fairness_report_from_synthetic,
                    )

                    df_ref = fairness_report_from_synthetic()
                    result = single_candidate_fairness_flag(gender, age_group, hire_prob, df_ref)

                    # Save
                    st.session_state.candidate_data.update({
                        "gender": gender,
                        "age_group": age_group,
                        "fairness_flag": result["fairness_flag"],
                        "bias_notes": result["bias_notes"],
                    })
                    st.session_state.analysis_complete["fairness"] = True

                    cid = cd.get("candidate_id")
                    if cid:
                        try:
                            from database.queries.crud import save_fairness_report
                            save_fairness_report(
                                cid, gender, age_group,
                                result["fairness_flag"], result["bias_notes"]
                            )
                        except Exception:
                            pass

                    st.divider()
                    c1, c2, c3 = st.columns(3)
                    c1.metric("👤 Gender", gender)
                    c2.metric("🎂 Age Group", age_group)
                    c3.metric("🚨 Bias Flag", "⚠️ Flagged" if result["fairness_flag"] else "✅ Clear")

                    st.divider()
                    if result["fairness_flag"]:
                        st.error(f"🚨 **Potential Bias Detected**\n\n{result['bias_notes']}")
                        st.warning(
                            "**Recommended Action:** Have a human recruiter independently review "
                            "this hiring decision before proceeding."
                        )
                    else:
                        st.success(f"✅ **No significant bias detected**\n\n{result['bias_notes']}")

                    # Group comparison
                    st.divider()
                    st.subheader("📊 Group Comparison (vs Reference Dataset)")
                    _plot_group_comparison(df_ref, gender, age_group, hire_prob)

                except Exception as e:
                    st.error(f"Fairness analysis error: {e}")

    # ── Tab 2: Population-level fairness dashboard ───────────────────────────
    with tab2:
        st.subheader("Population-Level Fairness Analysis")
        st.info("Analysis based on 1,000 synthetic candidates across all domains.")

        n_sample = st.slider("Sample size for analysis", 100, 1000, 500, 50)

        if st.button("📊 Run Population Analysis", use_container_width=True):
            with st.spinner("Computing fairness metrics across population..."):
                try:
                    from ml.fairness.fairness_analyzer import (
                        fairness_report_from_synthetic,
                        compute_full_fairness_report,
                        plot_fairness_bars,
                    )

                    df = fairness_report_from_synthetic(n_sample)
                    report = compute_full_fairness_report(df)
                    import matplotlib.pyplot as plt

                    st.divider()

                    # Flags summary
                    st.subheader("🚦 Fairness Summary")
                    flags = report.get("flags", [])
                    for flag in flags:
                        st.markdown(f"- {flag}")

                    st.divider()

                    # Bar charts
                    st.subheader("📊 Selection Rate by Protected Attribute")
                    fig = plot_fairness_bars(report)
                    st.pyplot(fig, use_container_width=True)
                    plt.close()

                    st.divider()

                    # Numeric breakdown tables
                    col1, col2 = st.columns(2)
                    for i, attr in enumerate(["gender", "age_group"]):
                        col = col1 if i == 0 else col2
                        with col:
                            st.subheader(f"📋 {attr.replace('_', ' ').title()} Breakdown")
                            attr_data = report.get(attr, {})
                            rates = attr_data.get("rates", {})
                            if rates:
                                df_disp = pd.DataFrame(
                                    [(g, f"{r:.1%}") for g, r in rates.items()],
                                    columns=["Group", "Selection Rate"]
                                )
                                st.dataframe(df_disp, use_container_width=True, hide_index=True)
                                st.metric(
                                    "Disparity (max-min)",
                                    f"{attr_data.get('disparity', 0):.1%}",
                                    delta=None
                                )
                                dir_impact = attr_data.get("disparate_impact_ratio", 1.0)
                                if dir_impact < 0.8:
                                    st.error(f"🚨 Disparate Impact Ratio: {dir_impact:.3f} (< 0.8 = violation)")
                                else:
                                    st.success(f"✅ Disparate Impact Ratio: {dir_impact:.3f} (≥ 0.8 = OK)")

                    st.divider()
                    st.subheader("📘 Fairness Metrics Explained")
                    with st.expander("What do these metrics mean?"):
                        st.markdown("""
**Demographic Parity:** Different groups should have similar selection rates.
A disparity > 15% typically warrants investigation.

**Disparate Impact Ratio (80% Rule):** The selection rate of the lowest group
divided by the highest group. A ratio < 0.8 is considered a legal concern
under EEOC guidelines.

**What to do when bias is detected:**
1. Review model features for proxy variables (e.g., zip code, school name)
2. Apply fairness constraints (e.g., Fairlearn's `ExponentiatedGradient`)
3. Implement human-in-the-loop review for flagged cases
4. Document decisions for audit trail
                        """)

                except Exception as e:
                    st.error(f"Population analysis error: {e}")


def _plot_group_comparison(df_ref, gender, age_group, hire_prob):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor("#0e1117")

    for ax, (attr, val) in zip(axes, [("gender", gender), ("age_group", age_group)]):
        ax.set_facecolor("#1a1d2e")
        if attr not in df_ref.columns:
            continue

        groups = df_ref[attr].unique()
        colors = []
        rates = []
        labels = []
        for g in sorted(groups):
            subset = df_ref[df_ref[attr] == g]
            rate = subset["hired"].mean()
            rates.append(rate)
            labels.append(g)
            colors.append("#667eea" if g == val else "#2d3748")

        bars = ax.bar(labels, rates, color=colors, edgecolor="none")
        # Candidate marker
        ax.axhline(hire_prob, color="#fbbf24", linestyle="--", linewidth=1.5,
                   label=f"This candidate ({hire_prob:.1%})")

        ax.set_title(f"By {attr.replace('_', ' ').title()}", color="white", fontsize=10)
        ax.set_ylabel("Selection Rate", color="white")
        ax.tick_params(colors="white", rotation=20, labelsize=8)
        ax.legend(facecolor="#2d3748", labelcolor="white", fontsize=7)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{rate:.1%}", ha="center", color="white", fontsize=8)

    plt.suptitle("Candidate vs Population Selection Rates", color="white",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()
