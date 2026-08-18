"""
Putting Consumers in Control — interactive companion app
Streamlit UI. All stats/ML live in core.py.
Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import core

st.set_page_config(page_title="BNPL — Control & Purchase Intention",
                   page_icon="🧾", layout="wide")

# ---------- cached loaders ----------
@st.cache_data
def get_data():
    return core.load_data("bnpl_clean.csv")

@st.cache_resource
def get_model(_df):
    return core.fit_persona_model(_df)

df = get_data()
model = get_model(df)

NAVY, ORANGE = "#1F3A5F", "#B5651D"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})

# ---------- sidebar ----------
st.sidebar.title("🧾 BNPL Study")
st.sidebar.caption("Putting Consumers in Control: due-date customization in Buy-Now-Pay-Later")
page = st.sidebar.radio("Go to", ["Overview", "Results dashboard", "Persona classifier", "Explore segments"])
st.sidebar.markdown("---")
st.sidebar.info("Companion to the IIM Calcutta term paper.\nData: 93 collected, 72 analysed.\n"
                "Prof. Rashmi Kumari · Term IV")

# =========================================================== OVERVIEW
if page == "Overview":
    st.title("Does letting people choose their payment date make them buy?")
    st.markdown(
        "This app is an interactive companion to our study on **Buy-Now-Pay-Later (BNPL)**. "
        "We tested whether giving consumers **control over the day their instalments are due** "
        "(a *Customizable* schedule) increases purchase intention compared with a provider-set (*Fixed*) schedule.")

    r = core.oneway(core.analysable(df), "PI")
    h3 = core.cell_means(df)  # noqa
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Analysed sample", "72", "of 93 collected")
    c2.metric("Purchase intention", f"{r['mC']:.2f} vs {r['mF']:.2f}", f"+{r['mC']-r['mF']:.2f} with control")
    c3.metric("H1 significance", f"p = {r['p']:.3f}", f"d = {r['d']:.2f} (medium)")
    c4.metric("H3 price moderation", "p = .95", "no effect", delta_color="off")

    st.markdown("### What we found")
    st.markdown(
        "- **The manipulation worked strongly** — people who could choose felt far more in control (p < .001).\n"
        "- **H1 — control raised purchase intention** by ~0.6 points, a medium effect that *just* missed significance "
        "(p = .058). With a larger sample this would very likely cross the line.\n"
        "- **H2 — the mechanism** (control → more affordable, less painful) pointed the right way but wasn't confirmed "
        "at this sample size.\n"
        "- **H3 — price did *not* moderate** the effect (interaction p = .95): control helped the same amount for "
        "cheap and expensive purchases.\n"
        "- **Segments matter** — the effect is carried by disciplined, control-oriented consumers and disappears for "
        "the financially stretched (see *Persona classifier*).")
    st.caption("Sample drawn predominantly from IIM Calcutta MBA students; results are promising but interim.")

# =========================================================== RESULTS DASHBOARD
elif page == "Results dashboard":
    st.title("Interactive results")
    st.caption("Filter the analysed sample and watch the comparison recompute.")

    a, b, c = st.columns(3)
    dv = a.selectbox("Outcome", list(core.DV_LABELS.keys()),
                     format_func=lambda k: core.DV_LABELS[k])
    price = b.radio("Purchase price", ["All", "Low", "High"], horizontal=True)
    persona = c.selectbox("Consumer segment", ["All"] + list(core.PERSONA_INFO.keys()))

    d = core.analysable(df, price=price, persona=persona, model=model)
    r = core.oneway(d, dv)

    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(5.2, 4))
        means = [r["mF"], r["mC"]]; errs = [r["seF"], r["seC"]]
        ax.bar([0, 1], means, yerr=errs, capsize=6, width=0.6,
               color=[ORANGE, NAVY], edgecolor="white")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Fixed", "Customizable"])
        ax.set_ylim(1, 7); ax.set_ylabel(core.DV_LABELS[dv])
        for x, m in zip([0, 1], means):
            if not np.isnan(m): ax.text(x, m + 0.15, f"{m:.2f}", ha="center", fontweight="bold")
        ax.set_title(f"{core.DV_LABELS[dv]} by condition", fontweight="bold")
        st.pyplot(fig)
    with right:
        st.metric("Customizable", f"{r['mC']:.2f}" if not np.isnan(r['mC']) else "—", f"n = {r['nC']}")
        st.metric("Fixed", f"{r['mF']:.2f}" if not np.isnan(r['mF']) else "—", f"n = {r['nF']}")
        if not np.isnan(r["p"]):
            st.metric("ANOVA", f"F = {r['F']:.2f}", f"p = {r['p']:.3f}", delta_color="off")
            st.metric("Effect size", f"d = {r['d']:.2f}", delta_color="off")
        if r["nC"] < 10 or r["nF"] < 10:
            st.warning("Small cell(s) after filtering — read with caution.")

    st.markdown("### H3 — does price change the effect?")
    cm = core.cell_means(df, "PI")
    fig2, ax2 = plt.subplots(figsize=(5.6, 3.8))
    for sch, col in core.COND_COLORS.items():
        ys = [cm.loc[(sch, pg), "mean"] for pg in ["Low", "High"]]
        es = [cm.loc[(sch, pg), "std"] / np.sqrt(cm.loc[(sch, pg), "count"]) for pg in ["Low", "High"]]
        ax2.errorbar(["Low", "High"], ys, yerr=es, marker="o", ms=9, lw=2.2, capsize=5, color=col, label=sch)
    ax2.set_ylim(1, 7); ax2.set_ylabel("Purchase intention"); ax2.set_xlabel("Purchase price")
    ax2.legend(title="Schedule"); ax2.set_title("Control × price interaction (p = .95)", fontweight="bold")
    st.pyplot(fig2)
    st.caption("Parallel lines → price does not moderate the effect of control.")

# =========================================================== PERSONA CLASSIFIER
elif page == "Persona classifier":
    st.title("Which BNPL consumer are you?")
    st.caption("Rate yourself on ten money-habit statements (1 = strongly disagree, 7 = strongly agree). "
               "We place you in one of three segments found in the data and show how *people like you* responded to control.")

    defaults = [5, 5, 5, 5, 4, 4, 5, 5, 4, 5]
    vals = []
    cols = st.columns(2)
    for i, (lab, dfl) in enumerate(zip(core.HABIT_LABELS, defaults)):
        with cols[i % 2]:
            vals.append(st.slider(lab, 1, 7, dfl))

    persona, cid = core.classify(model, vals)
    info = core.PERSONA_INFO[persona]
    gaps = core.persona_gaps(df, model)
    g = gaps.loc[persona]

    st.markdown("---")
    st.markdown(f"<h2 style='color:{info['color']}'>You are: {persona}</h2>", unsafe_allow_html=True)
    st.write(info["blurb"])
    m1, m2, m3 = st.columns(3)
    m1.metric("With control (Customizable)", f"{g['Customizable']:.2f}")
    m2.metric("Without control (Fixed)", f"{g['Fixed']:.2f}")
    m3.metric("Effect of control for this segment", f"{g['Gap']:+.2f}",
              "points of purchase intention", delta_color="normal" if g["Gap"] > 0 else "inverse")
    st.info("**What this means for BNPL design:** " + info["implication"])

    # user profile vs segment average
    prof = model["profile"].loc[persona].values
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(core.HABIT_LABELS))
    ax.barh(y - 0.2, vals, height=0.4, color=info["color"], label="You")
    ax.barh(y + 0.2, prof, height=0.4, color="#c9c9c9", label="Segment average")
    ax.set_yticks(y); ax.set_yticklabels(core.HABIT_LABELS); ax.invert_yaxis()
    ax.set_xlim(1, 7); ax.set_xlabel("Rating (1–7)"); ax.legend(loc="lower right")
    ax.set_title("Your answers vs. your segment", fontweight="bold")
    st.pyplot(fig)
    st.caption("Segment-by-condition cells are small, so the per-segment effect is indicative, not conclusive.")

# =========================================================== EXPLORE SEGMENTS
else:
    st.title("The three consumer segments")
    st.caption(f"k-means on the 10-item money-habits battery (N = {int(df[core.HABIT_COLS].dropna().shape[0])}).")

    c1, c2 = st.columns(2)
    with c1:
        ks, inertia = core.elbow(df)
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        ax.plot(ks, inertia, "o-", color=NAVY, lw=2); ax.axvline(3, ls="--", color=ORANGE)
        ax.set_xlabel("Number of clusters (k)"); ax.set_ylabel("Inertia"); ax.set_title("Elbow plot", fontweight="bold")
        ax.text(3.1, max(inertia) * 0.9, "k = 3", color=ORANGE)
        st.pyplot(fig)
    with c2:
        sizes = model["sizes"]
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        ax.bar(range(len(sizes)), sizes.values,
               color=[core.PERSONA_INFO[p]["color"] for p in sizes.index], edgecolor="white")
        ax.set_xticks(range(len(sizes))); ax.set_xticklabels([p.replace(" ", "\n") for p in sizes.index], fontsize=8)
        ax.set_ylabel("Respondents"); ax.set_title("Segment sizes", fontweight="bold")
        for i, v in enumerate(sizes.values): ax.text(i, v + 0.5, str(v), ha="center", fontweight="bold")
        st.pyplot(fig)

    st.markdown("### Standardized money-habit profiles")
    prof = model["profile"]
    clu = df.dropna(subset=core.HABIT_COLS)
    z = (prof - clu[core.HABIT_COLS].mean().values) / clu[core.HABIT_COLS].std(ddof=0).values
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(z.T.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(z.index))); ax.set_xticklabels(z.index, fontsize=9)
    ax.set_yticks(range(len(core.HABIT_LABELS))); ax.set_yticklabels(core.HABIT_LABELS, fontsize=9)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            ax.text(i, j, f"{z.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Std. mean (z)")
    ax.set_title("Blue = below average · Red = above average", fontweight="bold")
    st.pyplot(fig)

    st.markdown("### How each segment responded to control")
    gaps = core.persona_gaps(df, model)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(gaps))
    ax.bar(x - 0.2, gaps["Fixed"], width=0.4, color=ORANGE, label="Fixed", edgecolor="white")
    ax.bar(x + 0.2, gaps["Customizable"], width=0.4, color=NAVY, label="Customizable", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels([p.replace(" ", "\n") for p in gaps.index], fontsize=8)
    ax.set_ylim(1, 7); ax.set_ylabel("Mean purchase intention"); ax.legend()
    ax.set_title("Control lifts the Planner most, the Stretched not at all", fontweight="bold")
    st.pyplot(fig)
    st.dataframe(gaps.round(2))
