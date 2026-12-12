"""
IsoForest Lab — Flask + scikit-learn Backend Service

Accepts CSV file uploads or built-in sample dataset selections, runs
scikit-learn's IsolationForest algorithm, and returns anomaly scores,
decision function scores, binary labels (-1 anomaly / +1 normal),
and an optional 2D decision boundary contour grid.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from sklearn.ensemble import IsolationForest

MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_CSV_ROWS = 10_000
MAX_CSV_COLUMNS = 50
EULER_MASCHERONI = 0.5772156649015329

DIST_DIR = Path(__file__).resolve().parent.parent / "dist"

app = Flask(
    __name__,
    static_folder=str(DIST_DIR) if DIST_DIR.exists() else None,
    static_url_path="",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_CSV_BYTES

allowed_origins = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173")
CORS(app, origins=[origin.strip() for origin in allowed_origins.split(",") if origin.strip()])


def _avg_path_length_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return float(2.0 * (np.log(n - 1) + EULER_MASCHERONI) - (2.0 * (n - 1)) / n)


def _build_sample_datasets() -> dict[str, dict[str, Any]]:
    rng_fraud = np.random.default_rng(1042)
    retail_n, high_n = 155, 70
    fraud_normal = pd.DataFrame(
        {
            "transaction_id": [f"TX-{i + 1:04d}" for i in range(retail_n + high_n)],
            "amount_usd": np.round(
                np.concatenate(
                    [
                        np.clip(rng_fraud.normal(58, 24, retail_n), 4, None),
                        np.clip(rng_fraud.normal(185, 42, high_n), 85, None),
                    ]
                ),
                2,
            ),
            "minutes_since_prev": np.round(
                np.concatenate(
                    [
                        np.clip(rng_fraud.normal(145, 58, retail_n), 8, None),
                        np.clip(rng_fraud.normal(310, 85, high_n), 30, None),
                    ]
                ),
                2,
            ),
            "distance_km": np.round(
                np.clip(rng_fraud.normal(9.5, 5.2, retail_n + high_n), 0.4, None), 2
            ),
            "merchant_risk_index": np.round(
                np.clip(rng_fraud.normal(0.22, 0.08, retail_n + high_n), 0.05, 0.62), 2
            ),
        }
    )
    fraud_anomalies = pd.DataFrame(
        [
            ("TX-0226", 612.4, 2.1, 412.0, 0.89),
            ("TX-0227", 548.9, 1.4, 368.5, 0.84),
            ("TX-0228", 724.0, 3.8, 520.2, 0.92),
            ("TX-0229", 485.5, 0.9, 290.4, 0.78),
            ("TX-0230", 668.2, 4.2, 488.0, 0.91),
            ("TX-0231", 590.1, 18.5, 610.3, 0.87),
            ("TX-0232", 432.8, 1.8, 184.2, 0.81),
            ("TX-0233", 762.5, 11.2, 445.0, 0.95),
            ("TX-0234", 518.0, 2.7, 332.8, 0.83),
            ("TX-0235", 388.4, 0.6, 540.1, 0.79),
            ("TX-0236", 640.7, 520.0, 495.4, 0.88),
            ("TX-0237", 14.2, 0.3, 742.6, 0.93),
            ("TX-0238", 695.0, 6.4, 275.9, 0.86),
            ("TX-0239", 462.3, 495.0, 390.2, 0.82),
            ("TX-0240", 580.6, 1.1, 622.0, 0.90),
        ],
        columns=fraud_normal.columns,
    )
    df_fraud = pd.concat([fraud_normal, fraud_anomalies], ignore_index=True).sample(
        frac=1.0, random_state=1042
    ).reset_index(drop=True)

    rng_net = np.random.default_rng(2088)
    api_n, rpc_n = 160, 82
    net_normal = pd.DataFrame(
        {
            "flow_id": [f"FL-{i + 1:04d}" for i in range(api_n + rpc_n)],
            "packets_per_sec": np.round(
                np.concatenate(
                    [
                        np.clip(rng_net.normal(85, 22, api_n), 12, None),
                        np.clip(rng_net.normal(165, 30, rpc_n), 40, None),
                    ]
                ),
                2,
            ),
            "avg_payload_bytes": np.round(
                np.concatenate(
                    [
                        np.clip(rng_net.normal(520, 110, api_n), 120, None),
                        np.clip(rng_net.normal(1120, 145, rpc_n), 600, None),
                    ]
                ),
                2,
            ),
            "failed_auth_count": np.round(
                np.abs(rng_net.normal(0.4, 0.8, api_n + rpc_n))
            ).astype(int),
            "session_duration_s": np.round(
                np.clip(rng_net.normal(42, 16, api_n + rpc_n), 1.5, None), 2
            ),
        }
    )
    net_anomalies = pd.DataFrame(
        [
            ("FL-0243", 485.2, 64.0, 2, 4.2),
            ("FL-0244", 542.8, 58.0, 1, 3.1),
            ("FL-0245", 610.5, 72.0, 0, 2.8),
            ("FL-0246", 438.0, 88.0, 4, 6.5),
            ("FL-0247", 515.4, 62.0, 1, 3.9),
            ("FL-0248", 392.1, 95.0, 3, 5.1),
            ("FL-0249", 124.0, 1850.0, 0, 198.4),
            ("FL-0250", 142.5, 1940.0, 1, 224.0),
            ("FL-0251", 118.2, 1785.0, 0, 182.6),
            ("FL-0252", 155.8, 2040.0, 0, 241.5),
            ("FL-0253", 98.4, 1690.0, 0, 175.2),
            ("FL-0254", 228.0, 310.0, 24, 18.4),
            ("FL-0255", 265.4, 290.0, 31, 14.2),
            ("FL-0256", 194.2, 340.0, 19, 22.0),
            ("FL-0257", 248.7, 275.0, 28, 16.5),
            ("FL-0258", 580.0, 1420.0, 14, 154.0),
            ("FL-0259", 462.3, 152.0, 22, 9.8),
            ("FL-0260", 340.5, 1890.0, 11, 210.3),
        ],
        columns=net_normal.columns,
    )
    df_net = pd.concat([net_normal, net_anomalies], ignore_index=True).sample(
        frac=1.0, random_state=2088
    ).reset_index(drop=True)

    rng_qc = np.random.default_rng(3117)
    qc_n = 206
    temps = rng_qc.normal(54.2, 2.8, qc_n)
    vibs = np.clip(rng_qc.normal(1.45, 0.24, qc_n) + (temps - 54.2) * 0.03, 0.25, None)
    qc_normal = pd.DataFrame(
        {
            "unit_batch": [f"CNC-{i + 1:04d}" for i in range(qc_n)],
            "bearing_temp_c": np.round(temps, 2),
            "vibration_rms_mms": np.round(vibs, 2),
            "spindle_torque_nm": np.round(np.clip(rng_qc.normal(42.5, 3.6, qc_n), 18, None), 2),
            "acoustic_db": np.round(np.clip(rng_qc.normal(64.0, 2.2, qc_n), 52, None), 2),
        }
    )
    qc_faults = pd.DataFrame(
        [
            ("CNC-0207", 71.4, 3.42, 58.2, 79.4),
            ("CNC-0208", 74.8, 3.85, 61.5, 82.1),
            ("CNC-0209", 68.9, 3.12, 55.4, 76.8),
            ("CNC-0210", 76.2, 4.18, 64.0, 84.5),
            ("CNC-0211", 66.5, 2.94, 52.8, 74.2),
            ("CNC-0212", 72.1, 3.56, 59.1, 80.3),
            ("CNC-0213", 55.8, 3.64, 43.2, 78.6),
            ("CNC-0214", 53.4, 3.28, 41.9, 76.1),
            ("CNC-0215", 70.2, 1.52, 62.4, 75.5),
            ("CNC-0216", 73.5, 1.68, 65.1, 77.9),
            ("CNC-0217", 41.2, 0.32, 19.4, 51.8),
            ("CNC-0218", 42.8, 0.28, 21.1, 52.4),
            ("CNC-0219", 69.4, 3.31, 57.6, 79.0),
            ("CNC-0220", 78.0, 4.42, 66.8, 86.2),
        ],
        columns=qc_normal.columns,
    )
    df_qc = pd.concat([qc_normal, qc_faults], ignore_index=True).sample(
        frac=1.0, random_state=3117
    ).reset_index(drop=True)

    return {
        "credit-fraud": {
            "meta": {
                "id": "credit-fraud",
                "name": "Credit Card Transactions",
                "domain": "Fraud Detection",
                "description": "Cardholder purchases featuring normal retail clusters alongside velocity-burst and high-distance fraudulent outliers.",
                "rowCount": len(df_fraud),
                "numericColumns": [
                    "amount_usd",
                    "minutes_since_prev",
                    "distance_km",
                    "merchant_risk_index",
                ],
                "defaultX": "amount_usd",
                "defaultY": "distance_km",
                "defaultZ": "merchant_risk_index",
                "recommendedContamination": 0.06,
            },
            "df": df_fraud,
        },
        "network-intrusion": {
            "meta": {
                "id": "network-intrusion",
                "name": "Network Traffic Telemetry",
                "domain": "Network Security",
                "description": "Enterprise flow logs capturing packet rates, payload sizes, and auth failures with flood and exfiltration anomalies.",
                "rowCount": len(df_net),
                "numericColumns": [
                    "packets_per_sec",
                    "avg_payload_bytes",
                    "failed_auth_count",
                    "session_duration_s",
                ],
                "defaultX": "packets_per_sec",
                "defaultY": "avg_payload_bytes",
                "defaultZ": "failed_auth_count",
                "recommendedContamination": 0.07,
            },
            "df": df_net,
        },
        "manufacturing-qc": {
            "meta": {
                "id": "manufacturing-qc",
                "name": "CNC Spindle Quality Control",
                "domain": "Quality Control",
                "description": "Precision machining sensor readings monitoring bearing temperature, RMS vibration, torque, and acoustic output.",
                "rowCount": len(df_qc),
                "numericColumns": [
                    "bearing_temp_c",
                    "vibration_rms_mms",
                    "spindle_torque_nm",
                    "acoustic_db",
                ],
                "defaultX": "bearing_temp_c",
                "defaultY": "vibration_rms_mms",
                "defaultZ": "spindle_torque_nm",
                "recommendedContamination": 0.06,
            },
            "df": df_qc,
        },
    }


SAMPLE_DATASETS = _build_sample_datasets()


def _parse_feature_list(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [item.strip() for item in text.split(",") if item.strip()]
    return []


def _parse_bool(raw: Any, default: bool = True) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lower = raw.lower()
        if lower in ("true", "1", "yes"):
            return True
        if lower in ("false", "0", "no"):
            return False
    return default


@app.get("/api/health")
def health() -> Response:
    return jsonify({"status": "ok", "service": "isoforest-lab", "engine": "flask-scikit-learn"})


@app.get("/api/datasets")
def list_datasets() -> Response:
    return jsonify({"datasets": [entry["meta"] for entry in SAMPLE_DATASETS.values()]})


@app.get("/api/datasets/<dataset_id>/csv")
def download_sample_csv(dataset_id: str) -> Response:
    if dataset_id not in SAMPLE_DATASETS:
        return jsonify({"error": "Unknown sample dataset ID."}), 404
    csv_body = SAMPLE_DATASETS[dataset_id]["df"].to_csv(index=False)
    return Response(
        csv_body,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}.csv"'},
    )


@app.post("/api/analyze")
def analyze() -> Response:
    start = time.perf_counter()
    try:
        payload = request.form.to_dict() if request.files or request.form else (request.get_json(silent=True) or {})

        raw_contamination = payload.get("contamination", "auto")
        if raw_contamination in (None, "", "auto"):
            contamination: str | float = "auto"
        else:
            c_val = float(raw_contamination)
            if not (0.001 <= c_val <= 0.5):
                return jsonify({"error": 'contamination must be "auto" or between 0.001 and 0.50.'}), 400
            contamination = c_val

        n_estimators = int(payload.get("n_estimators", payload.get("nEstimators", 100)))
        if not (10 <= n_estimators <= 500):
            return jsonify({"error": "n_estimators must be between 10 and 500."}), 400

        raw_max_samples = payload.get("max_samples", payload.get("maxSamples", "auto"))
        if raw_max_samples in (None, "", "auto"):
            max_samples: str | int = "auto"
        else:
            ms_val = int(raw_max_samples)
            if not (16 <= ms_val <= 4096):
                return jsonify({"error": 'max_samples must be "auto" or between 16 and 4096.'}), 400
            max_samples = ms_val

        random_state = int(payload.get("random_state", payload.get("randomState", 42)))
        requested_features = _parse_feature_list(payload.get("features") or payload.get("selectedFeatures"))
        include_grid = _parse_bool(payload.get("include_grid", payload.get("includeGrid", True)), True)

        if "file" in request.files:
            uploaded = request.files["file"]
            raw_bytes = uploaded.read()
            if len(raw_bytes) > MAX_CSV_BYTES:
                return jsonify({"error": "Uploaded CSV exceeds the 5 MB limit."}), 413
            df = pd.read_csv(io.BytesIO(raw_bytes))
            dataset_name = re.sub(r"[^\w.\-\s]", "", uploaded.filename or "uploaded.csv")[:80] or "Uploaded CSV"
            default_x = ""
            default_y = ""
        elif isinstance(payload.get("csvText"), str) and payload["csvText"].strip():
            csv_text = payload["csvText"]
            if len(csv_text.encode("utf-8")) > MAX_CSV_BYTES:
                return jsonify({"error": "CSV payload exceeds the 5 MB limit."}), 413
            df = pd.read_csv(io.StringIO(csv_text))
            raw_name = str(payload.get("datasetName", "Uploaded CSV"))
            dataset_name = re.sub(r"[^\w.\-\s]", "", raw_name)[:80] or "Uploaded CSV"
            default_x = ""
            default_y = ""
        else:
            dataset_id = str(payload.get("datasetId") or payload.get("dataset_id") or "credit-fraud")
            if dataset_id not in SAMPLE_DATASETS:
                return jsonify({"error": "Provide a CSV upload or a valid sample datasetId."}), 400
            entry = SAMPLE_DATASETS[dataset_id]
            df = entry["df"].copy()
            dataset_name = entry["meta"]["name"]
            default_x = entry["meta"]["defaultX"]
            default_y = entry["meta"]["defaultY"]

        if len(df.columns) > MAX_CSV_COLUMNS:
            return jsonify({"error": f"CSV exceeds maximum of {MAX_CSV_COLUMNS} columns."}), 400
        if len(df) > MAX_CSV_ROWS:
            return jsonify({"error": f"CSV exceeds maximum of {MAX_CSV_ROWS} rows."}), 400

        all_columns = [str(c) for c in df.columns]
        numeric_columns = [str(c) for c in df.select_dtypes(include=[np.number]).columns]
        if len(numeric_columns) < 2:
            return jsonify({"error": "Dataset must contain at least 2 numeric columns."}), 400

        used_features = [f for f in requested_features if f in numeric_columns] or numeric_columns
        x_col = str(payload.get("x_col") or payload.get("xCol") or default_x or used_features[0])
        if x_col not in numeric_columns:
            x_col = used_features[0]
        y_col = str(payload.get("y_col") or payload.get("yCol") or default_y or numeric_columns[1])
        if y_col not in numeric_columns:
            y_col = next((c for c in numeric_columns if c != x_col), x_col)

        required_cols = list(dict.fromkeys([*used_features, x_col, y_col]))
        clean_df = df.dropna(subset=required_cols).copy()
        dropped_rows = int(len(df) - len(clean_df))
        if len(clean_df) < 5:
            return jsonify({"error": "At least 5 complete numeric rows are required."}), 400

        X = clean_df[used_features].to_numpy(dtype=float)
        resolved_max_samples = min(256, len(X)) if max_samples == "auto" else min(max_samples, len(X))

        model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=resolved_max_samples,
            contamination=contamination,
            random_state=random_state,
        )
        model.fit(X)

        score_samples = model.score_samples(X)  # -2^(-E(h(x))/c(n))
        decision_scores = model.decision_function(X)
        labels = model.predict(X)
        anomaly_scores = -score_samples  # s(x, n) in (0, 1]

        c_factor = _avg_path_length_factor(resolved_max_samples)
        avg_paths = -np.log2(np.clip(anomaly_scores, 1e-12, 1.0)) * c_factor

        feature_stats = []
        for col in numeric_columns:
            vals = clean_df[col].dropna().to_numpy(dtype=float)
            feature_stats.append(
                {
                    "name": col,
                    "min": round(float(np.min(vals)), 4),
                    "max": round(float(np.max(vals)), 4),
                    "mean": round(float(np.mean(vals)), 4),
                    "median": round(float(np.median(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                }
            )

        decision_grid = None
        if include_grid and x_col in used_features and y_col in used_features and x_col != y_col:
            xi = used_features.index(x_col)
            yi = used_features.index(y_col)
            x_min, x_max = float(clean_df[x_col].min()), float(clean_df[x_col].max())
            y_min, y_max = float(clean_df[y_col].min()), float(clean_df[y_col].max())
            if x_max > x_min and y_max > y_min:
                grid_steps = 34
                x_pad = (x_max - x_min) * 0.08
                y_pad = (y_max - y_min) * 0.08
                x_vals = np.linspace(x_min - x_pad, x_max + x_pad, grid_steps)
                y_vals = np.linspace(y_min - y_pad, y_max + y_pad, grid_steps)
                xx, yy = np.meshgrid(x_vals, y_vals)

                medians = np.median(X, axis=0)
                grid_matrix = np.tile(medians, (grid_steps * grid_steps, 1))
                grid_matrix[:, xi] = xx.ravel()
                grid_matrix[:, yi] = yy.ravel()
                z_scores = model.decision_function(grid_matrix).reshape(grid_steps, grid_steps)

                decision_grid = {
                    "xCol": x_col,
                    "yCol": y_col,
                    "xValues": [round(float(v), 4) for v in x_vals],
                    "yValues": [round(float(v), 4) for v in y_vals],
                    "zScores": [[round(float(z), 4) for z in row] for row in z_scores],
                }

        points = []
        for idx_pos, (orig_idx, row) in enumerate(clean_df.iterrows()):
            row_values = {}
            num_values = {}
            for col in all_columns:
                val = row[col]
                if pd.isna(val):
                    row_values[col] = ""
                elif isinstance(val, (np.floating, float)):
                    f_val = float(val)
                    row_values[col] = f_val
                    if col in numeric_columns:
                        num_values[col] = f_val
                elif isinstance(val, (np.integer, int)):
                    i_val = int(val)
                    row_values[col] = i_val
                    if col in numeric_columns:
                        num_values[col] = float(i_val)
                else:
                    row_values[col] = str(val)

            points.append(
                {
                    "index": int(orig_idx) + 1,
                    "values": row_values,
                    "numericValues": num_values,
                    "avgPathLength": round(float(avg_paths[idx_pos]), 4),
                    "anomalyScore": round(float(anomaly_scores[idx_pos]), 4),
                    "decisionScore": round(float(decision_scores[idx_pos]), 4),
                    "label": -1 if int(labels[idx_pos]) == -1 else 1,
                }
            )

        anomaly_count = int(np.sum(labels == -1))
        n_samples = len(clean_df)
        offset = float(model.offset_)
        compute_ms = round((time.perf_counter() - start) * 1000.0, 1)

        return jsonify(
            {
                "datasetName": dataset_name,
                "rowCount": n_samples,
                "droppedRows": dropped_rows,
                "allColumns": all_columns,
                "numericColumns": numeric_columns,
                "usedFeatures": used_features,
                "xCol": x_col,
                "yCol": y_col,
                "params": {
                    "contamination": contamination,
                    "effectiveContamination": round(anomaly_count / n_samples, 4),
                    "nEstimators": n_estimators,
                    "maxSamples": resolved_max_samples,
                    "randomState": random_state,
                },
                "summary": {
                    "anomalyCount": anomaly_count,
                    "inlierCount": n_samples - anomaly_count,
                    "anomalyRate": round((anomaly_count / n_samples) * 100.0, 2),
                    "thresholdScore": round(-offset, 4),
                    "offset": round(offset, 4),
                    "meanAnomalyScore": round(float(np.mean(anomaly_scores)), 4),
                    "maxAnomalyScore": round(float(np.max(anomaly_scores)), 4),
                    "computeTimeMs": compute_ms,
                },
                "featureStats": feature_stats,
                "points": points,
                "decisionGrid": decision_grid,
            }
        )
    except (ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return jsonify({"error": "Invalid CSV format or model parameter values."}), 400
    except Exception:
        return jsonify({"error": "Unable to process the dataset with the requested parameters."}), 400


@app.get("/")
@app.get("/<path:path>")
def serve_frontend(path: str = "") -> Response:
    if not DIST_DIR.exists():
        return jsonify({"message": "Flask API is running. Build the React frontend with `npm run build` to serve static assets."})
    candidate = (DIST_DIR / path).resolve()
    if path and str(candidate).startswith(str(DIST_DIR) + os.sep) and candidate.is_file():
        return send_from_directory(DIST_DIR, path)
    return send_from_directory(DIST_DIR, "index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
