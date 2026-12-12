import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

export function HowItWorksView({ onJumpToExplorer }: { onJumpToExplorer: () => void }) {
  return (
    <div className="max-w-4xl mx-auto px-6 py-10 space-y-12">
      <header className="space-y-3 border-b border-slate-200 pb-8">
        <p className="text-xs font-medium text-blue-600">Unsupervised Anomaly Detection</p>
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">
          How Isolation Forest Detects Outliers
        </h1>
        <p className="text-base text-slate-600 leading-relaxed max-w-2xl">
          Instead of modeling what normal behavior looks like, Isolation Forest directly isolates
          unusual points. Because anomalies are few and different, random axis-aligned partitions
          separate them in far fewer splits than clustered inliers.
        </p>
      </header>

      {/* Quick Start Instructions */}
      <section className="space-y-5">
        <h2 className="text-lg font-semibold text-slate-900">Quick-Start Workflow</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2">
            <p className="text-xs font-mono text-slate-400">01</p>
            <h3 className="text-sm font-semibold text-slate-900">Load or Upload Data</h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Pick one of the three built-in domain datasets (Fraud, Network Security, or CNC
              Quality Control) or drag and drop any CSV containing at least two numeric columns.
            </p>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2">
            <p className="text-xs font-mono text-slate-400">02</p>
            <h3 className="text-sm font-semibold text-slate-900">Tune Hyperparameters</h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Adjust Contamination to control sensitivity and Number of Estimators to stabilize
              ensemble scoring. Results recompute live with zero page reloads.
            </p>
          </div>
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2">
            <p className="text-xs font-mono text-slate-400">03</p>
            <h3 className="text-sm font-semibold text-slate-900">Inspect & Export</h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              Switch between 2D contours, score histograms, and 3D views. Click any crimson diamond
              to inspect its exact path length and export the labeled CSV.
            </p>
          </div>
        </div>
      </section>

      {/* Scoring Mathematics */}
      <section className="space-y-4 border-t border-slate-200 pt-8">
        <h2 className="text-lg font-semibold text-slate-900">Anomaly Score Formulation</h2>
        <p className="text-sm text-slate-600 leading-relaxed max-w-3xl">
          Each Isolation Tree (iTree) recursively selects a random feature and a uniform random
          split value between that feature&apos;s current minimum and maximum until points are
          isolated. Across an ensemble of trees, the average path length{' '}
          <span className="font-mono text-slate-900">E(h(x))</span> is normalized against the
          expected unsuccessful binary search tree depth{' '}
          <span className="font-mono text-slate-900">c(n)</span>:
        </p>

        <div className="bg-white border border-slate-200 rounded-lg p-5 font-mono text-sm text-slate-900 space-y-2">
          <div>s(x, n) = 2 ^ ( -E(h(x)) / c(n) )</div>
          <div className="text-xs text-slate-500">
            c(n) = 2 * H(n - 1) - 2(n - 1) / n, where H(i) = ln(i) + 0.5772156649
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-sm">
          <div className="p-4 bg-white border border-slate-200 rounded-lg">
            <div className="font-mono font-semibold text-red-600">s(x, n) → 1.0</div>
            <p className="text-xs text-slate-600 mt-1">
              Very short isolation paths — strongly isolated anomaly.
            </p>
          </div>
          <div className="p-4 bg-white border border-slate-200 rounded-lg">
            <div className="font-mono font-semibold text-amber-700">s(x, n) ≈ 0.5</div>
            <p className="text-xs text-slate-600 mt-1">
              Borderline observation near the default auto decision boundary.
            </p>
          </div>
          <div className="p-4 bg-white border border-slate-200 rounded-lg">
            <div className="font-mono font-semibold text-blue-600">s(x, n) &lt; 0.5</div>
            <p className="text-xs text-slate-600 mt-1">
              Deep isolation paths inside dense regions — normal inlier.
            </p>
          </div>
        </div>
      </section>

      {/* Parameter Tuning Reference */}
      <section className="space-y-4 border-t border-slate-200 pt-8">
        <h2 className="text-lg font-semibold text-slate-900">Parameter Tuning Guide</h2>
        <div className="overflow-x-auto bg-white border border-slate-200 rounded-lg">
          <table className="w-full text-left border-collapse text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-xs font-semibold text-slate-600">
                <th className="py-3 px-4">Parameter</th>
                <th className="py-3 px-4">Typical Range</th>
                <th className="py-3 px-4">Practical Effect on Detection</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs text-slate-700">
              <tr>
                <td className="py-3 px-4 font-mono font-medium text-slate-900">contamination</td>
                <td className="py-3 px-4 font-mono tabular-nums">auto or 0.01 – 0.40</td>
                <td className="py-3 px-4 leading-relaxed">
                  Sets the proportion of observations flagged as anomalies. Raising contamination
                  lowers the score threshold, flagging more borderline points; lowering it keeps
                  only the most extreme outliers.
                </td>
              </tr>
              <tr>
                <td className="py-3 px-4 font-mono font-medium text-slate-900">n_estimators</td>
                <td className="py-3 px-4 font-mono tabular-nums">10 – 300 (default 100)</td>
                <td className="py-3 px-4 leading-relaxed">
                  Number of Isolation Trees in the ensemble. Low counts (10–30) have higher score
                  variance; 100–200 trees produce smooth, stable decision contours.
                </td>
              </tr>
              <tr>
                <td className="py-3 px-4 font-mono font-medium text-slate-900">max_samples</td>
                <td className="py-3 px-4 font-mono tabular-nums">auto (256) or 64 – 512</td>
                <td className="py-3 px-4 leading-relaxed">
                  Subsample size drawn per tree. Smaller subsamples mitigate swamping and masking
                  effects while keeping inference fast.
                </td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="pt-2">
          <button
            type="button"
            onClick={onJumpToExplorer}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-md transition-colors whitespace-nowrap"
          >
            Return to Interactive Explorer
          </button>
        </div>
      </section>
    </div>
  );
}

const CURL_EXAMPLE = `curl -X POST http://localhost:5000/api/analyze \\
  -F "file=@credit_card_transactions.csv" \\
  -F "contamination=0.06" \\
  -F "n_estimators=100" \\
  -F "x_col=amount_usd" \\
  -F "y_col=distance_km"`;

const FLASK_CMD = `# Run the included Flask + scikit-learn backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gunicorn --bind 0.0.0.0:5000 app:app`;

const CLOUD_RUN_CMD = `# Deploy container directly to Google Cloud Run
gcloud run deploy isoforest-lab \\
  --source . \\
  --region us-central1 \\
  --allow-unauthenticated`;

function CopyableCodeBlock({ title, code }: { title: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable in restricted iframe contexts
    }
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="flex items-center justify-between px-4 py-2.5 bg-slate-50 border-b border-slate-200">
        <span className="text-xs font-medium text-slate-700">{title}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap"
        >
          {copied ? (
            <>
              <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
              Copied
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" aria-hidden="true" />
              Copy
            </>
          )}
        </button>
      </div>
      <pre className="p-4 text-xs font-mono text-slate-800 overflow-x-auto leading-relaxed">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function FlaskDeployView() {
  return (
    <div className="max-w-4xl mx-auto px-6 py-10 space-y-10">
      <header className="space-y-3 border-b border-slate-200 pb-8">
        <p className="text-xs font-medium text-blue-600">REST API & Cloud Deployment</p>
        <h1 className="text-3xl font-bold tracking-tight text-slate-900">
          Flask + scikit-learn Backend & Deployment
        </h1>
        <p className="text-base text-slate-600 leading-relaxed max-w-2xl">
          This repository includes a production-ready Python Flask microservice using{' '}
          <span className="font-mono text-slate-900">sklearn.ensemble.IsolationForest</span>{' '}
          alongside the live full-stack workbench, sharing an identical REST contract for CSV
          uploads, anomaly scoring, and cloud deployment.
        </p>
      </header>

      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-slate-900">API Endpoints</h2>
        <div className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-200 text-xs">
          <div className="p-4 flex flex-col sm:flex-row sm:items-baseline gap-2 sm:gap-4">
            <span className="font-mono font-semibold text-blue-700 w-44 shrink-0">
              POST /api/analyze
            </span>
            <span className="text-slate-600">
              Accepts multipart CSV file uploads or JSON dataset payloads along with{' '}
              <span className="font-mono text-slate-900">contamination</span>,{' '}
              <span className="font-mono text-slate-900">n_estimators</span>,{' '}
              <span className="font-mono text-slate-900">max_samples</span>, and feature columns.
              Returns anomaly scores, path lengths, labels (-1 / +1), and a 2D decision contour grid.
            </span>
          </div>
          <div className="p-4 flex flex-col sm:flex-row sm:items-baseline gap-2 sm:gap-4">
            <span className="font-mono font-semibold text-blue-700 w-44 shrink-0">
              GET /api/datasets
            </span>
            <span className="text-slate-600">
              Returns metadata and recommended defaults for the built-in Fraud Detection, Network
              Security, and CNC Quality Control datasets.
            </span>
          </div>
          <div className="p-4 flex flex-col sm:flex-row sm:items-baseline gap-2 sm:gap-4">
            <span className="font-mono font-semibold text-blue-700 w-44 shrink-0">
              GET /api/datasets/:id/csv
            </span>
            <span className="text-slate-600">
              Downloads any built-in example dataset as a formatted CSV file for inspection or
              offline testing.
            </span>
          </div>
          <div className="p-4 flex flex-col sm:flex-row sm:items-baseline gap-2 sm:gap-4">
            <span className="font-mono font-semibold text-blue-700 w-44 shrink-0">
              GET /api/health
            </span>
            <span className="text-slate-600">
              Readiness probe endpoint for Docker, Google Cloud Run, and Render health checks.
            </span>
          </div>
        </div>
      </section>

      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-slate-900">Run & Deploy Commands</h2>
        <div className="space-y-4">
          <CopyableCodeBlock title="Test CSV Upload via cURL" code={CURL_EXAMPLE} />
          <CopyableCodeBlock title="Start Flask + scikit-learn Service Locally" code={FLASK_CMD} />
          <CopyableCodeBlock title="Deploy to Google Cloud Run" code={CLOUD_RUN_CMD} />
        </div>
      </section>
    </div>
  );
}
