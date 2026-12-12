import { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, Download, X } from 'lucide-react';
import { AnomalyTable } from './components/AnomalyTable';
import { ControlSidebar } from './components/ControlSidebar';
import { FlaskDeployView, HowItWorksView } from './components/GuideViews';
import { PlotlyChart } from './components/PlotlyChart';
import type { ChartMode } from './components/PlotlyChart';
import { serializeToCsv } from './lib/csv';
import type {
  AnalysisResponse,
  AnalyzedPoint,
  ContaminationSetting,
  DatasetMetadata,
} from './lib/types';

type ActiveTab = 'explorer' | 'table' | 'guide' | 'deploy';

type DatasetSource =
  | { type: 'sample'; id: string }
  | { type: 'upload'; name: string; csvText: string };

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('explorer');
  const [datasets, setDatasets] = useState<DatasetMetadata[]>([]);
  const [source, setSource] = useState<DatasetSource>({ type: 'sample', id: 'credit-fraud' });

  // Model & Visualization parameters
  const [contamination, setContamination] = useState<ContaminationSetting>(0.06);
  const [nEstimators, setNEstimators] = useState<number>(100);
  const [maxSamples, setMaxSamples] = useState<number | 'auto'>('auto');
  const [randomState, setRandomState] = useState<number>(42);
  const [selectedFeatures, setSelectedFeatures] = useState<string[]>([]);
  const [xCol, setXCol] = useState<string>('amount_usd');
  const [yCol, setYCol] = useState<string>('distance_km');
  const [zCol, setZCol] = useState<string>('merchant_risk_index');
  const [showContour, setShowContour] = useState<boolean>(true);
  const [chartMode, setChartMode] = useState<ChartMode>('scatter2d');

  // Results & UI state
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [selectedPoint, setSelectedPoint] = useState<AnalyzedPoint | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const isInitialDatasetLoad = useRef<boolean>(true);

  // Load built-in dataset catalog on mount
  useEffect(() => {
    let active = true;
    fetch('/api/datasets')
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load dataset catalog.');
        return res.json();
      })
      .then((data: { datasets: DatasetMetadata[] }) => {
        if (!active) return;
        setDatasets(data.datasets);
        const first = data.datasets[0];
        if (first && isInitialDatasetLoad.current) {
          isInitialDatasetLoad.current = false;
          setSelectedFeatures(first.numericColumns);
          setXCol(first.defaultX);
          setYCol(first.defaultY);
          setZCol(first.defaultZ ?? first.numericColumns[2] ?? first.defaultY);
          setContamination(first.recommendedContamination);
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : 'Unable to reach backend API.');
        }
      });

    return () => {
      active = false;
    };
  }, []);

  // Run Isolation Forest dynamically whenever dataset or parameters change
  useEffect(() => {
    const timer = window.setTimeout(async () => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setIsLoading(true);
      setError(null);

      try {
        const payload: Record<string, unknown> = {
          contamination,
          n_estimators: nEstimators,
          max_samples: maxSamples,
          random_state: randomState,
          features: selectedFeatures,
          x_col: xCol,
          y_col: yCol,
          include_grid: showContour && chartMode === 'scatter2d',
        };

        if (source.type === 'sample') {
          payload.datasetId = source.id;
        } else {
          payload.csvText = source.csvText;
          payload.datasetName = source.name;
        }

        const res = await fetch('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
          signal: controller.signal,
        });

        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || 'Analysis failed.');
        }

        const typed = data as AnalysisResponse;
        setAnalysis(typed);

        // Keep axis & feature selections synchronized when dataset columns change
        if (selectedFeatures.length === 0 || !selectedFeatures.every((f) => typed.numericColumns.includes(f))) {
          setSelectedFeatures(typed.usedFeatures);
        }
        if (!typed.numericColumns.includes(xCol)) {
          setXCol(typed.xCol);
        }
        if (!typed.numericColumns.includes(yCol)) {
          setYCol(typed.yCol);
        }
        if (!typed.numericColumns.includes(zCol)) {
          setZCol(
            typed.numericColumns.find((c) => c !== typed.xCol && c !== typed.yCol) ??
              typed.numericColumns[0] ??
              '',
          );
        }

        // Update currently inspected point if still present
        setSelectedPoint((prev) => {
          if (!prev) return null;
          return typed.points.find((p) => p.index === prev.index) ?? null;
        });
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to run Isolation Forest.');
      } finally {
        if (!controller.signal.aborted) {
          setIsLoading(false);
        }
      }
    }, 140);

    return () => {
      window.clearTimeout(timer);
    };
  }, [
    source,
    contamination,
    nEstimators,
    maxSamples,
    randomState,
    selectedFeatures,
    xCol,
    yCol,
    zCol,
    showContour,
    chartMode,
  ]);

  const handleSelectSample = useCallback(
    (id: string) => {
      const meta = datasets.find((d) => d.id === id);
      setSelectedPoint(null);
      setSource({ type: 'sample', id });
      if (meta) {
        setSelectedFeatures(meta.numericColumns);
        setXCol(meta.defaultX);
        setYCol(meta.defaultY);
        setZCol(meta.defaultZ ?? meta.numericColumns[2] ?? meta.defaultY);
        setContamination(meta.recommendedContamination);
      }
    },
    [datasets],
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      setError(null);
      setIsLoading(true);
      setSelectedPoint(null);

      try {
        const csvText = await file.text();
        const formData = new FormData();
        formData.append('file', file);
        formData.append('contamination', String(contamination));
        formData.append('n_estimators', String(nEstimators));
        formData.append('max_samples', String(maxSamples));
        formData.append('random_state', String(randomState));
        formData.append('include_grid', String(showContour));

        const res = await fetch('/api/analyze', {
          method: 'POST',
          body: formData,
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || 'Could not parse uploaded CSV.');
        }

        const typed = data as AnalysisResponse;
        setAnalysis(typed);
        setSelectedFeatures(typed.usedFeatures);
        setXCol(typed.xCol);
        setYCol(typed.yCol);
        setZCol(
          typed.numericColumns.find((c) => c !== typed.xCol && c !== typed.yCol) ??
            typed.numericColumns[0] ??
            '',
        );
        setSource({ type: 'upload', name: file.name, csvText });
      } catch (err) {
        setError(err instanceof Error ? err.message : 'CSV upload failed.');
      } finally {
        setIsLoading(false);
      }
    },
    [contamination, nEstimators, maxSamples, randomState, showContour],
  );

  const handleToggleFeature = useCallback((col: string) => {
    setSelectedFeatures((prev) => {
      if (prev.includes(col)) {
        if (prev.length <= 1) return prev;
        return prev.filter((c) => c !== col);
      }
      return [...prev, col];
    });
  }, []);

  const handleResetDefaults = useCallback(() => {
    setNEstimators(100);
    setMaxSamples('auto');
    setRandomState(42);
    setShowContour(true);
    if (source.type === 'sample') {
      const meta = datasets.find((d) => d.id === source.id);
      if (meta) {
        setContamination(meta.recommendedContamination);
        setSelectedFeatures(meta.numericColumns);
        setXCol(meta.defaultX);
        setYCol(meta.defaultY);
        setZCol(meta.defaultZ ?? meta.numericColumns[2] ?? meta.defaultY);
        return;
      }
    }
    setContamination('auto');
    if (analysis) {
      setSelectedFeatures(analysis.numericColumns);
    }
  }, [source, datasets, analysis]);

  const handleExportCsv = useCallback(() => {
    if (!analysis) return;
    const headers = [
      ...analysis.allColumns,
      'anomaly_score',
      'decision_score',
      'avg_path_length',
      'anomaly_label',
      'classification',
    ];
    const exportRows = analysis.points.map((point) => ({
      ...point.values,
      anomaly_score: point.anomalyScore,
      decision_score: point.decisionScore,
      avg_path_length: point.avgPathLength,
      anomaly_label: point.label,
      classification: point.label === -1 ? 'anomaly' : 'normal',
    }));
    const csvContent = serializeToCsv(headers, exportRows);
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const safeName = analysis.datasetName.toLowerCase().replace(/[^a-z0-9]+/g, '_');
    link.download = `${safeName}_anomalies.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, [analysis]);

  const handleSelectTablePoint = useCallback(
    (point: AnalyzedPoint) => {
      setSelectedPoint(point);
      if (activeTab === 'table') {
        setActiveTab('explorer');
      }
    },
    [activeTab],
  );

  const canUse3d = (analysis?.numericColumns.length ?? 0) >= 3;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="h-14 bg-white border-b border-slate-200 px-6 flex items-center justify-between gap-8 sticky top-0 z-20">
        <button
          type="button"
          onClick={() => setActiveTab('explorer')}
          className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 rounded"
        >
          IsoForest Lab
        </button>

        <nav className="flex items-center gap-6 overflow-x-auto" aria-label="Primary navigation">
          {(
            [
              ['explorer', 'Explorer'],
              ['table', 'Data Table'],
              ['guide', 'How It Works'],
              ['deploy', 'Flask & Deploy'],
            ] as const
          ).map(([tabKey, label]) => {
            const isActive = activeTab === tabKey;
            return (
              <button
                key={tabKey}
                type="button"
                onClick={() => setActiveTab(tabKey)}
                className={`h-14 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'border-blue-600 text-slate-900'
                    : 'border-transparent text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            );
          })}
        </nav>

        <div className="shrink-0">
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={!analysis}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:bg-slate-300 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Export CSV
          </button>
        </div>
      </header>

      {/* Main Content Area */}
      {activeTab === 'guide' ? (
        <main className="flex-1">
          <HowItWorksView onJumpToExplorer={() => setActiveTab('explorer')} />
        </main>
      ) : activeTab === 'deploy' ? (
        <main className="flex-1">
          <FlaskDeployView />
        </main>
      ) : (
        <div className="flex-1 flex flex-col lg:flex-row min-h-0">
          <ControlSidebar
            datasets={datasets}
            activeSource={
              source.type === 'sample'
                ? { type: 'sample', id: source.id }
                : { type: 'upload', name: source.name }
            }
            numericColumns={analysis?.numericColumns ?? []}
            selectedFeatures={selectedFeatures}
            xCol={xCol}
            yCol={yCol}
            zCol={zCol}
            showZCol={chartMode === 'scatter3d'}
            contamination={contamination}
            nEstimators={nEstimators}
            maxSamples={maxSamples}
            randomState={randomState}
            showContour={showContour}
            isLoading={isLoading}
            onSelectSample={handleSelectSample}
            onUploadFile={handleUploadFile}
            onChangeXCol={setXCol}
            onChangeYCol={setYCol}
            onChangeZCol={setZCol}
            onToggleFeature={handleToggleFeature}
            onChangeContamination={setContamination}
            onChangeEstimators={setNEstimators}
            onChangeMaxSamples={setMaxSamples}
            onChangeRandomState={setRandomState}
            onToggleContour={setShowContour}
            onResetDefaults={handleResetDefaults}
          />

          <main className="flex-1 min-w-0 bg-white flex flex-col">
            {error && (
              <div
                role="alert"
                className="mx-6 mt-5 px-4 py-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-800 flex items-center justify-between gap-3"
              >
                <div className="flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 text-red-600 shrink-0" aria-hidden="true" />
                  <span>{error}</span>
                </div>
                <button
                  type="button"
                  onClick={() => setError(null)}
                  aria-label="Dismiss error"
                  className="text-red-600 hover:text-red-800"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            )}

            {/* Flat 4-Column Metric Strip */}
            <div className="grid grid-cols-2 xl:grid-cols-4 border-b border-slate-200 divide-y xl:divide-y-0 divide-x divide-slate-200">
              <div className="px-6 py-4">
                <p className="text-xs text-slate-500">Total Samples</p>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
                    {analysis ? analysis.rowCount.toLocaleString() : '—'}
                  </span>
                  <span className="text-xs text-slate-500 font-mono">
                    {analysis ? `${analysis.usedFeatures.length} features` : ''}
                  </span>
                </div>
              </div>

              <div className="px-6 py-4">
                <p className="text-xs text-slate-500">Detected Anomalies</p>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-2xl font-semibold font-mono tabular-nums text-red-600">
                    {analysis ? analysis.summary.anomalyCount.toLocaleString() : '—'}
                  </span>
                  <span className="text-xs font-mono tabular-nums text-red-700">
                    {analysis ? `▲ ${analysis.summary.anomalyRate.toFixed(1)}%` : ''}
                  </span>
                </div>
              </div>

              <div className="px-6 py-4">
                <p className="text-xs text-slate-500">Normal Inliers</p>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
                    {analysis ? analysis.summary.inlierCount.toLocaleString() : '—'}
                  </span>
                  <span className="text-xs font-mono tabular-nums text-blue-700">
                    {analysis ? `● ${(100 - analysis.summary.anomalyRate).toFixed(1)}%` : ''}
                  </span>
                </div>
              </div>

              <div className="px-6 py-4">
                <p className="text-xs text-slate-500">Score Threshold</p>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
                    {analysis ? analysis.summary.thresholdScore.toFixed(3) : '—'}
                  </span>
                  <span className="text-xs font-mono tabular-nums text-slate-500">
                    {analysis ? `max ${analysis.summary.maxAnomalyScore.toFixed(3)}` : ''}
                  </span>
                </div>
              </div>
            </div>

            {activeTab === 'explorer' ? (
              <>
                {/* Visualization Stage Toolbar */}
                <div className="px-6 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
                  <div className="min-w-0">
                    <h1 className="text-base font-semibold text-slate-900 truncate">
                      {analysis?.datasetName ?? 'Loading dataset...'}
                    </h1>
                    <p className="text-xs text-slate-500 mt-0.5">
                      {analysis
                        ? `${analysis.params.nEstimators} estimators · subsample ${analysis.params.maxSamples} · ${
                            analysis.params.contamination === 'auto'
                              ? 'auto cutoff'
                              : `${(analysis.params.contamination * 100).toFixed(1)}% contamination`
                          }${analysis.droppedRows > 0 ? ` · ${analysis.droppedRows} incomplete rows skipped` : ''}`
                        : 'Preparing Isolation Forest ensemble'}
                    </p>
                  </div>

                  {/* Functional Chart Mode Switcher */}
                  <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                    <button
                      type="button"
                      onClick={() => setChartMode('scatter2d')}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        chartMode === 'scatter2d'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      2D Scatter
                    </button>
                    <button
                      type="button"
                      onClick={() => setChartMode('histogram')}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        chartMode === 'histogram'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      Score Distribution
                    </button>
                    <button
                      type="button"
                      disabled={!canUse3d}
                      onClick={() => setChartMode('scatter3d')}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        chartMode === 'scatter3d'
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900 disabled:text-slate-400 disabled:cursor-not-allowed'
                      }`}
                    >
                      3D Space
                    </button>
                  </div>
                </div>

                {/* Plotly Interactive Stage */}
                <div className="relative px-4 pt-2 pb-4 bg-white">
                  {analysis ? (
                    <div className={isLoading ? 'opacity-60 transition-opacity' : 'transition-opacity'}>
                      <PlotlyChart
                        analysis={analysis}
                        chartMode={chartMode}
                        zCol={zCol}
                        showContour={showContour}
                        selectedRowIndex={selectedPoint?.index ?? null}
                        onSelectPoint={setSelectedPoint}
                      />
                    </div>
                  ) : (
                    <div className="h-[460px] lg:h-[520px] flex items-center justify-center text-sm text-slate-500">
                      Running Isolation Forest model...
                    </div>
                  )}
                </div>

                {/* Selected Point Inspector Strip */}
                {selectedPoint && analysis && (
                  <div className="mx-6 mb-5 px-4 py-3.5 bg-slate-50 border border-slate-200 rounded-lg space-y-2.5">
                    <div className="flex items-center justify-between gap-4">
                      <div className="flex items-center gap-3 text-xs">
                        <span className="font-semibold text-slate-900 font-mono">
                          Row #{selectedPoint.index}
                        </span>
                        <span aria-hidden="true" className="text-slate-300">
                          ·
                        </span>
                        <span
                          className={`font-medium ${
                            selectedPoint.label === -1 ? 'text-red-600' : 'text-blue-700'
                          }`}
                        >
                          {selectedPoint.label === -1 ? '▲ Detected Anomaly (-1)' : '● Normal Inlier (+1)'}
                        </span>
                        <span aria-hidden="true" className="text-slate-300">
                          ·
                        </span>
                        <span className="font-mono tabular-nums text-slate-700">
                          Score {selectedPoint.anomalyScore.toFixed(4)}
                        </span>
                        <span aria-hidden="true" className="text-slate-300">
                          ·
                        </span>
                        <span className="font-mono tabular-nums text-slate-600">
                          Avg path {selectedPoint.avgPathLength.toFixed(2)} splits
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => setSelectedPoint(null)}
                        aria-label="Close point inspector"
                        className="text-slate-400 hover:text-slate-700"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                    <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs">
                      {analysis.allColumns.map((col) => (
                        <div key={col} className="flex items-baseline gap-1.5">
                          <span className="text-slate-500">{col.replace(/_/g, ' ')}:</span>
                          <span className="font-mono tabular-nums font-medium text-slate-900">
                            {String(selectedPoint.values[col] ?? '—')}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Compact Anomalies Table directly below chart */}
                {analysis && (
                  <AnomalyTable
                    analysis={analysis}
                    selectedRowIndex={selectedPoint?.index ?? null}
                    onSelectPoint={setSelectedPoint}
                    compact
                  />
                )}
              </>
            ) : (
              analysis && (
                <AnomalyTable
                  analysis={analysis}
                  selectedRowIndex={selectedPoint?.index ?? null}
                  onSelectPoint={handleSelectTablePoint}
                />
              )
            )}
          </main>
        </div>
      )}
    </div>
  );
}
