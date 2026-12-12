# IsoForest Lab — Interactive Anomaly Detection System

An interactive full-stack anomaly detection workbench powered by the **Isolation Forest** algorithm and **Plotly.js**. Upload custom CSV datasets or explore built-in fraud, network security, and industrial quality-control datasets, tune model hyperparameters in real time, and inspect detected anomalies with 2D decision contours, score distributions, and 3D feature plots.

---

## Features

- **Interactive Plotly.js Visualizations**
  - **2D Scatter & Decision Contour**: Highlights anomalies in high-contrast crimson diamonds against normal inliers, with an optional Isolation Forest decision boundary contour surface.
  - **Anomaly Score Distribution**: Overlapping histograms of normal vs. anomalous scores with a live threshold marker that moves as you adjust `contamination`.
  - **3D Feature Space**: Interactive orbitable 3D scatter plot for datasets with three or more numeric features.
  - **Click-to-Inspect & Tabular Explorer**: Click any point on the plot or row in the sortable table to inspect exact feature values, average tree path length $E(h(x))$, and anomaly score $s(x, n)$.
- **Dynamic Hyperparameter Controls (No Page Refresh)**
  - `contamination` (`auto` or manual `0.01` – `0.40`)
  - `n_estimators` (`10` – `300` isolation trees)
  - `max_samples` (`auto (256)` or `64` – `512`)
  - `random_state` seed and multi-feature subset selection
- **Built-in Example Datasets & CSV Upload**
  - **Credit Card Transactions** (Fraud Detection)
  - **Network Traffic Telemetry** (Network Security)
  - **CNC Spindle Quality Control** (Industrial Quality Control)
  - Drag-and-drop CSV upload (up to 5 MB, 10,000 rows) plus one-click export of labeled CSV results.
- **Dual-Runtime Backend Parity**
  - **Python Flask + scikit-learn** (`backend/app.py`): Production microservice using `sklearn.ensemble.IsolationForest`, `pandas`, and `gunicorn`.
  - **Node.js / Express Full-Stack Server** (`server.ts`): Self-contained TypeScript Isolation Forest engine sharing the exact same REST API contract for zero-setup previewing.

---

## Project Structure

```text
├── backend/
│   ├── app.py                 # Flask + scikit-learn IsolationForest REST API
│   └── requirements.txt       # Python dependencies
├── src/
│   ├── components/
│   │   ├── PlotlyChart.tsx    # 2D scatter/contour, histogram, and 3D Plotly views
│   │   ├── ControlSidebar.tsx # CSV upload, sample datasets, and live sliders
│   │   ├── AnomalyTable.tsx   # Sortable, filterable observation grid
│   │   └── GuideViews.tsx     # Algorithm explainer & Flask deployment reference
│   ├── lib/
│   │   ├── isolationForest.ts # Deterministic Isolation Forest engine (Liu et al. 2008)
│   │   ├── sampleDatasets.ts  # Built-in domain datasets
│   │   ├── csv.ts             # RFC-4180 CSV parser & formula-safe exporter
│   │   └── types.ts           # Shared TypeScript interfaces
│   └── App.tsx                # Main interactive workbench
├── server.ts                  # Express + Vite full-stack server
├── Dockerfile                 # Multi-stage Docker build (React + Flask/scikit-learn)
├── render.yaml                # Render one-click deployment blueprint
└── README.md
```

---

## Local Setup

### Option A: Run with Flask + scikit-learn Backend (Python)

1. Build the React + Plotly.js frontend:
   ```bash
   npm install
   npm run build
   ```
2. Create a Python virtual environment and install backend dependencies:
   ```bash
   cd backend
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Start the Flask service (serves both `/api/*` and the built frontend):
   ```bash
   python app.py
   # Or with Gunicorn:
   gunicorn --bind 0.0.0.0:5000 app:app
   ```
   Open `http://localhost:5000`.

### Option B: Run Full-Stack Dev Server (Node.js + Vite)

```bash
npm install
npm run dev
```
Open `http://localhost:3000`.

---

## REST API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Health and readiness check |
| `/api/datasets` | `GET` | Lists built-in example datasets and defaults |
| `/api/datasets/:id/csv` | `GET` | Downloads a sample dataset as CSV |
| `/api/analyze` | `POST` | Accepts `multipart/form-data` (`file`) or JSON (`datasetId` / `csvText`) + model parameters; returns scores, labels (`-1` / `+1`), and 2D contour grid |

Example `curl` request against the Flask backend:

```bash
curl -X POST http://localhost:5000/api/analyze \
  -F "file=@credit-fraud.csv" \
  -F "contamination=0.06" \
  -F "n_estimators=100" \
  -F "x_col=amount_usd" \
  -F "y_col=distance_km"
```

---

## Cloud Deployment

### Google Cloud Run (Recommended)

The included multi-stage `Dockerfile` builds the React + Plotly.js frontend and serves it together with the Python Flask + scikit-learn API via Gunicorn:

```bash
gcloud run deploy isoforest-lab \
  --source . \
  --region us-central1 \
  --allow-unauthenticated
```

### Render

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository.
3. Render automatically detects `render.yaml` and `Dockerfile`, builds the container, and verifies `/api/health`.
