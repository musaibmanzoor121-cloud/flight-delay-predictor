# Deployment Guide — Flight Delay Predictor

## Current Deployment

- **Live URL**: https://flight-delay-predictor-zsfu8mj4f5xzppzhrrzxyt.streamlit.app/
- **Platform**: Streamlit Community Cloud
- **Main file**: `streamlit_app.py`
- **Python**: `3.11`

---

## Primary Path: Streamlit Community Cloud (Free)

1. Push this repository to GitHub on branch `main` (including `streamlit_app.py`, `.streamlit/config.toml`, `requirements.txt`, `src/flightdelay/`, and `artifacts/`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** and configure:
   - **Repository**: `<your-username>/flight-delay-predictor`
   - **Branch**: `main`
   - **Main file path**: `streamlit_app.py`
4. Open **Advanced settings** and select **Python 3.11**.
5. Click **Deploy**.

> **Note**: Streamlit Community Cloud apps go to sleep after a period of inactivity; visitors simply click the wake button on the page to start the app again.

---

## Self-Hosting (Docker / FastAPI + Vanilla Web UI)

The repository also includes a production `Dockerfile` serving the FastAPI backend (`api/main.py`) and static `web/` frontend on port `7860`:

```powershell
docker build -t flight-delay-predictor .
docker run -p 7860:7860 flight-delay-predictor
```

### Hugging Face Spaces (Note)
Hugging Face Docker Spaces now require a paid plan for new free accounts. If you have a paid Space or self-hosted container runtime:
- Set `sdk: docker` and `app_port: 7860` if deploying to a Space.
- `Dockerfile` installs `libgomp1` (required by LightGBM), runs as non-root `uid 1000`, and exposes `7860`.
- Current `artifacts/model.lgb` is ~0.6 MB (no Git LFS required); if a future model exceeds 10 MB, track `artifacts/model.lgb filter=lfs` in `.gitattributes`.
