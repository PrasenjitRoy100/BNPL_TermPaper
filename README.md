# Putting Consumers in Control — Streamlit companion app

An interactive companion to our IIM Calcutta term paper on Buy-Now-Pay-Later (BNPL).
It has four pages: **Overview**, an interactive **Results dashboard**, a **Persona classifier**
(rate yourself on 10 money-habit items and get placed in one of three data-driven segments), and
**Explore segments** (elbow plot, segment profiles, and how each segment responded to control).

## Files
- `app.py` — Streamlit UI
- `core.py` — all data/stats/ML logic (no Streamlit)
- `bnpl_clean.csv` — the cleaned survey data the app runs on (93 rows)
- `requirements.txt`

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the URL it prints (usually http://localhost:8501).

## Deploy a public link (Streamlit Community Cloud — free)
1. Push these four files to a **public GitHub repo** (keep them in the repo root).
2. Go to https://share.streamlit.io → sign in with GitHub → **Create app**.
3. Pick your repo/branch, set **Main file path = app.py**, click **Deploy**.
4. You get a shareable `https://<your-app>.streamlit.app` link in a couple of minutes.

That's it — no secrets or config needed; the data ships with the repo.
