# ============================================================
# Dockerfile — Fraud Detection API
# ============================================================
# A Dockerfile is read top to bottom. Each line is a "layer".
# Docker caches layers — if line 5 hasn't changed, it reuses
# the cached result instead of rebuilding. This makes
# subsequent builds much faster.

# ── BASE IMAGE ───────────────────────────────────────────────
# We start from an official Python image on Docker Hub.
# python:3.11-slim = Python 3.11 on minimal Debian Linux.
# WHY 3.11 not 3.14: the ML ecosystem (XGBoost, sklearn) is
# fully tested on 3.11. Newer versions can have compatibility issues.
# WHY slim: the full image is ~900MB. Slim is ~130MB.
# Smaller image = faster deployment, less storage cost.
FROM python:3.11-slim

# ── WORKING DIRECTORY ────────────────────────────────────────
# All subsequent commands run from this directory inside the container.
# Like doing `cd /app` before every command.
WORKDIR /app

# ── INSTALL DEPENDENCIES FIRST ───────────────────────────────
# WHY we copy requirements.txt BEFORE copying the rest of the code:
# Docker layer caching. If your code changes but requirements.txt
# doesn't, Docker reuses the cached pip install layer.
# If we copied everything first, ANY code change would trigger
# a full pip install — that's 3-5 minutes every build.
# This order makes rebuilds after code changes take ~5 seconds.
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt
# --no-cache-dir: don't store pip's download cache inside the image.
# Keeps image size smaller.

# ── COPY APPLICATION CODE ────────────────────────────────────
# Now copy everything else.
# .dockerignore prevents large files (creditcard.csv, __pycache__)
# from being included — we only want what the API needs to run.
COPY main.py .
COPY fraud_model.pkl .

# ── EXPOSE PORT ──────────────────────────────────────────────
# Document that the container listens on port 8000.
# This doesn't actually open the port — it's documentation
# for whoever runs the container (and for Render's auto-detection).
EXPOSE 8000

# ── START COMMAND ────────────────────────────────────────────
# The command that runs when the container starts.
# --host 0.0.0.0: listen on all network interfaces, not just localhost.
#   WHY: inside a container, localhost only refers to the container
#   itself. 0.0.0.0 lets external traffic (from Render's load balancer)
#   reach your API.
# --port 8000: the port to listen on.
# No --reload: that's for development only. In production we don't
# want the server watching for file changes.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]