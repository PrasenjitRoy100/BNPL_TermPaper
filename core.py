"""Core data, stats, and ML logic for the BNPL Streamlit app (no Streamlit imports)."""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

HABIT_COLS   = [f"H{i}" for i in range(1, 11)]
HABIT_LABELS = ["Control over money", "Decide how I repay", "Confident with finances",
                "Pay bills on time", "Buy on impulse", "Unplanned purchases",
                "Avoid borrowing", "Debt discomfort", "See BNPL as budgeting", "Good with numbers"]
DV_LABELS = {"PI": "Purchase intention", "AFF": "Perceived affordability",
             "PAIN": "Payment pain", "CTRL": "Perceived control"}
COND_COLORS = {"Customizable": "#1F3A5F", "Fixed": "#B5651D"}

PERSONA_INFO = {
    "Disciplined Planner": dict(
        color="#2E7D5B",
        blurb="Low impulsiveness, pays bills on time, financially confident, and likes to be in control of money.",
        implication="This is the segment most persuaded by choosing their own due-date — the prime audience for a "
                    "\u2018pick your payment date\u2019 feature."),
    "Anxious Impulsive Spender": dict(
        color="#C77D30",
        blurb="Shops readily and on impulse, yet is debt-averse and financially confident \u2014 buys easily but feels "
              "uneasy about owing money.",
        implication="Responds moderately to control; the interest-free, self-managed framing of BNPL fits this "
                    "buy-now-but-worry mindset."),
    "Financially Stretched": dict(
        color="#9C4F4F",
        blurb="Below average on financial confidence, control over money, and paying on time.",
        implication="Control does not move this segment \u2014 affordability, not agency, is the operative lever here."),
}

def load_data(path="bnpl_clean.csv"):
    return pd.read_csv(path)

# ----------------------------------------------------------------- clustering
def fit_persona_model(df, k=3, seed=42):
    """Fit scaler + KMeans on respondents with a complete habits battery.
    Returns a dict with the model, and a deterministic cluster->persona map."""
    clu = df.dropna(subset=HABIT_COLS).copy()
    scaler = StandardScaler().fit(clu[HABIT_COLS].values)
    X = scaler.transform(clu[HABIT_COLS].values)
    km = KMeans(n_clusters=k, n_init=25, random_state=seed).fit(X)
    clu["Cluster"] = km.labels_

    # centroids back in raw 1-7 units
    cent = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=HABIT_COLS)
    impulse    = cent[["H5", "H6"]].mean(axis=1)      # buy on impulse / unplanned
    confidence = cent[["H3", "H4"]].mean(axis=1)      # confident / pay on time

    # deterministic labelling so personas are stable regardless of KMeans label order
    stretched = int(confidence.idxmin())
    others = [c for c in range(k) if c != stretched]
    planner = int(min(others, key=lambda c: impulse[c]))
    spender = [c for c in others if c != planner][0]
    cluster2persona = {planner: "Disciplined Planner",
                       spender: "Anxious Impulsive Spender",
                       stretched: "Financially Stretched"}

    clu["Persona"] = clu["Cluster"].map(cluster2persona)
    profile = clu.groupby("Persona")[HABIT_COLS].mean()
    profile.columns = HABIT_LABELS
    sizes = clu["Persona"].value_counts()
    return dict(scaler=scaler, km=km, map=cluster2persona, clu=clu,
                profile=profile, sizes=sizes, centroids=cent, k=k, seed=seed)

def classify(model, values10):
    """values10: list/array of ten 1-7 ratings in HABIT_COLS order -> persona name."""
    x = model["scaler"].transform(np.asarray(values10, float).reshape(1, -1))
    cid = int(model["km"].predict(x)[0])
    return model["map"][cid], cid

def persona_gaps(df, model):
    """For each persona, mean purchase intention by condition (analysable sample) + the gap."""
    d = df[df["Include"] == True].dropna(subset=HABIT_COLS).copy()
    X = model["scaler"].transform(d[HABIT_COLS].values)
    d["Persona"] = pd.Series(model["km"].predict(X), index=d.index).map(model["map"])
    rows = []
    for p in PERSONA_INFO:
        sub = d[d.Persona == p]
        mc = sub[sub.Schedule == "Customizable"]["PI"].mean()
        mf = sub[sub.Schedule == "Fixed"]["PI"].mean()
        rows.append(dict(Persona=p, Customizable=mc, Fixed=mf, Gap=mc - mf,
                         nC=(sub.Schedule == "Customizable").sum(), nF=(sub.Schedule == "Fixed").sum()))
    return pd.DataFrame(rows).set_index("Persona")

# ----------------------------------------------------------------- experiment stats
def analysable(df, price=None, persona=None, model=None):
    d = df[df["Include"] == True].copy()
    if price in ("Low", "High"):
        d = d[d.PriceGroup == price]
    if persona and persona != "All" and model is not None:
        dd = d.dropna(subset=HABIT_COLS).copy()
        X = model["scaler"].transform(dd[HABIT_COLS].values)
        dd["Persona"] = pd.Series(model["km"].predict(X), index=dd.index).map(model["map"])
        d = dd[dd.Persona == persona]
    return d

def oneway(df, dv):
    c = df[df.Schedule == "Customizable"][dv].dropna()
    f = df[df.Schedule == "Fixed"][dv].dropna()
    out = dict(mC=c.mean(), mF=f.mean(), sdC=c.std(ddof=1), sdF=f.std(ddof=1),
               seC=c.std(ddof=1)/np.sqrt(len(c)) if len(c) else np.nan,
               seF=f.std(ddof=1)/np.sqrt(len(f)) if len(f) else np.nan,
               nC=len(c), nF=len(f))
    if len(c) >= 2 and len(f) >= 2:
        F, p = stats.f_oneway(c, f)
        sp = np.sqrt(((len(c)-1)*c.var(ddof=1)+(len(f)-1)*f.var(ddof=1))/(len(c)+len(f)-2))
        out.update(F=F, p=p, d=(c.mean()-f.mean())/sp)
    else:
        out.update(F=np.nan, p=np.nan, d=np.nan)
    return out

def cell_means(df, dv="PI"):
    d = df[(df["Include"] == True) & (df.PriceGroup.isin(["Low", "High"]))]
    return d.groupby(["Schedule", "PriceGroup"])[dv].agg(["mean", "std", "count"])

def elbow(df, kmax=10, seed=42):
    clu = df.dropna(subset=HABIT_COLS)
    X = StandardScaler().fit_transform(clu[HABIT_COLS].values)
    ks = list(range(1, kmax+1)); inertia = []
    for k in ks:
        inertia.append(KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).inertia_)
    return ks, inertia
