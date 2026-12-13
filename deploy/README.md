# Deployment Guide — GitHub & Hugging Face Spaces (Docker SDK)

## (a) Push to GitHub

1. Initialize Git (if not already initialized) and create an initial commit:
   ```powershell
   git init
   git branch -M main
   git add .
   git commit -m "Initial commit: Flight Delay Predictor"
   ```
2. Create an empty GitHub repository, add it as `origin`, and push:
   ```powershell
   git remote add origin https://github.com/<your-username>/flight-delay-predictor.git
   git push -u origin main
   ```

## (b) Create & Push to a Hugging Face Space (Docker SDK)

1. Go to **huggingface.co/new-space**.
2. Choose a Space name (e.g., `flight-delay-predictor`), select **Docker** as the Space SDK, and pick **Blank** as the template.
3. Add the Space as a Git remote:
   ```powershell
   git remote add space https://huggingface.co/spaces/<your-hf-username>/flight-delay-predictor
   ```
4. Push `main` to the Space using your Hugging Face username and a **Write** access token as the password:
   ```powershell
   git push space main
   ```

## (c) Verify Build Logs & Live URL

1. Open the **Logs** tab on your Hugging Face Space to confirm `Dockerfile` builds cleanly and Uvicorn starts on port `7860`.
2. Once the Space status turns **Running**, verify the endpoints:
   - `https://<your-hf-username>-flight-delay-predictor.hf.space/health` → `{"status": "ok", ...}`
   - `https://<your-hf-username>-flight-delay-predictor.hf.space/meta` → Airlines, airports, base rate
   - `https://<your-hf-username>-flight-delay-predictor.hf.space/` → Interactive web UI

## (d) Common Failures & Fixes

- **`libgomp.so.1: cannot open shared object file`**: LightGBM requires OpenMP. The `Dockerfile` installs `libgomp1` via `apt-get`; do not remove it.
- **Space stuck on "Building" or unreachable**: Hugging Face Spaces Docker SDK routes traffic to `app_port: 7860` (declared in `README.md` front matter and `EXPOSE 7860` / `--port 7860` in `Dockerfile`). Keep all three aligned.
- **Large `model.lgb` (> 10 MB) rejected by Hugging Face**: Current `artifacts/model.lgb` is ~0.6 MB (no Git LFS required). If a future model exceeds 10 MB, track `artifacts/model.lgb filter=lfs` in `.gitattributes` with `git lfs track "artifacts/model.lgb"`.
