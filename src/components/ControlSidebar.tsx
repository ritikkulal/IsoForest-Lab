import { useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';
import { Download, RotateCcw, Upload } from 'lucide-react';
import type { ContaminationSetting, DatasetMetadata } from '../lib/types';

interface ControlSidebarProps {
  datasets: DatasetMetadata[];
  activeSource: { type: 'sample'; id: string } | { type: 'upload'; name: string };
  numericColumns: string[];
  selectedFeatures: string[];
  xCol: string;
  yCol: string;
  zCol: string;
  showZCol: boolean;
  contamination: ContaminationSetting;
  nEstimators: number;
  maxSamples: number | 'auto';
  randomState: number;
  showContour: boolean;
  isLoading: boolean;
  onSelectSample: (id: string) => void;
  onUploadFile: (file: File) => void;
  onChangeXCol: (col: string) => void;
  onChangeYCol: (col: string) => void;
  onChangeZCol: (col: string) => void;
  onToggleFeature: (col: string) => void;
  onChangeContamination: (val: ContaminationSetting) => void;
  onChangeEstimators: (val: number) => void;
  onChangeMaxSamples: (val: number | 'auto') => void;
  onChangeRandomState: (val: number) => void;
  onToggleContour: (val: boolean) => void;
  onResetDefaults: () => void;
}

function formatColLabel(col: string): string {
  return col.replace(/_/g, ' ');
}

export function ControlSidebar({
  datasets,
  activeSource,
  numericColumns,
  selectedFeatures,
  xCol,
  yCol,
  zCol,
  showZCol,
  contamination,
  nEstimators,
  maxSamples,
  randomState,
  showContour,
  isLoading,
  onSelectSample,
  onUploadFile,
  onChangeXCol,
  onChangeYCol,
  onChangeZCol,
  onToggleFeature,
  onChangeContamination,
  onChangeEstimators,
  onChangeMaxSamples,
  onChangeRandomState,
  onToggleContour,
  onResetDefaults,
}: ControlSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = '';
    }
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      onUploadFile(file);
    }
  };

  const isAutoContam = contamination === 'auto';
  const numericContam = typeof contamination === 'number' ? contamination : 0.06;

  return (
    <aside className="w-full lg:w-[332px] shrink-0 bg-slate-50 border-b lg:border-b-0 lg:border-r border-slate-200 flex flex-col">
      {/* Section 1: Dataset Selection & CSV Upload */}
      <div className="p-5 border-b border-slate-200 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">Dataset Source</h2>
          {activeSource.type === 'sample' && (
            <a
              href={`/api/datasets/${activeSource.id}/csv`}
              download={`${activeSource.id}.csv`}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-600 hover:text-blue-700 whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              Sample CSV
            </a>
          )}
        </div>

        {/* Built-in example datasets */}
        <div className="space-y-1.5" role="radiogroup" aria-label="Example datasets">
          {datasets.map((ds) => {
            const isSelected = activeSource.type === 'sample' && activeSource.id === ds.id;
            return (
              <button
                key={ds.id}
                type="button"
                onClick={() => onSelectSample(ds.id)}
                className={`w-full text-left px-3 py-2.5 rounded-lg border transition-colors ${
                  isSelected
                    ? 'bg-white border-blue-600 text-slate-900'
                    : 'bg-transparent border-slate-200 text-slate-700 hover:bg-white hover:border-slate-300'
                }`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-xs font-semibold truncate">{ds.name}</span>
                  <span className="text-[11px] font-mono tabular-nums text-slate-500 shrink-0">
                    {ds.rowCount} rows
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 mt-0.5 truncate">
                  {ds.domain} · {ds.numericColumns.length} numeric features
                </p>
              </button>
            );
          })}
        </div>

        {/* Drag-and-drop CSV upload */}
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`rounded-lg border border-dashed p-3.5 text-center transition-colors ${
            isDragging
              ? 'border-blue-600 bg-blue-50/70'
              : activeSource.type === 'upload'
                ? 'border-blue-500 bg-white'
                : 'border-slate-300 bg-white/70 hover:border-slate-400'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            className="sr-only"
            aria-label="Upload CSV dataset"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isLoading}
            className="w-full flex flex-col items-center gap-1.5 text-xs text-slate-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 rounded"
          >
            <Upload className="w-4 h-4 text-slate-500" aria-hidden="true" />
            <span className="font-medium text-slate-900">
              {activeSource.type === 'upload' ? activeSource.name : 'Upload CSV dataset'}
            </span>
            <span className="text-[11px] text-slate-500">
              Drop a .csv file here or click to browse (max 5 MB)
            </span>
          </button>
        </div>
      </div>

      {/* Section 2: Isolation Forest Hyperparameters */}
      <div className="p-5 border-b border-slate-200 space-y-5">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">Model Parameters</h2>
          <button
            type="button"
            onClick={onResetDefaults}
            className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            Reset
          </button>
        </div>

        {/* Contamination parameter */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor="contamination-slider" className="text-xs font-medium text-slate-700">
              Contamination
            </label>
            <div className="flex items-center gap-1 p-0.5 bg-slate-200/80 rounded-md">
              <button
                type="button"
                onClick={() => onChangeContamination('auto')}
                className={`px-2 py-0.5 text-[11px] font-medium rounded whitespace-nowrap shrink-0 transition-colors ${
                  isAutoContam ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Auto
              </button>
              <button
                type="button"
                onClick={() => onChangeContamination(numericContam)}
                className={`px-2 py-0.5 text-[11px] font-medium rounded whitespace-nowrap shrink-0 transition-colors ${
                  !isAutoContam ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Manual
              </button>
            </div>
          </div>

          {isAutoContam ? (
            <p className="text-[11px] leading-relaxed text-slate-500">
              Using scikit-learn auto threshold (<span className="font-mono text-slate-700">score ≥ 0.50</span>). Switch to Manual to set an expected outlier ratio.
            </p>
          ) : (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs font-mono tabular-nums">
                <span className="text-slate-500">Expected outliers</span>
                <span className="font-semibold text-slate-900">{(numericContam * 100).toFixed(1)}%</span>
              </div>
              <input
                id="contamination-slider"
                type="range"
                min={0.01}
                max={0.4}
                step={0.01}
                value={numericContam}
                onChange={(e) => onChangeContamination(Number(e.target.value))}
                className="w-full lab-slider"
              />
              <div className="flex justify-between text-[10px] font-mono tabular-nums text-slate-400">
                <span>1%</span>
                <span>20%</span>
                <span>40%</span>
              </div>
            </div>
          )}
        </div>

        {/* Number of Estimators */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor="estimators-slider" className="text-xs font-medium text-slate-700">
              Number of Estimators
            </label>
            <span className="text-xs font-mono font-semibold tabular-nums text-slate-900">
              {nEstimators} trees
            </span>
          </div>
          <input
            id="estimators-slider"
            type="range"
            min={10}
            max={300}
            step={10}
            value={nEstimators}
            onChange={(e) => onChangeEstimators(Number(e.target.value))}
            className="w-full lab-slider"
          />
          <div className="flex justify-between text-[10px] font-mono tabular-nums text-slate-400">
            <span>10</span>
            <span>150</span>
            <span>300</span>
          </div>
        </div>

        {/* Max Samples & Random Seed */}
        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1.5">
            <label htmlFor="max-samples-select" className="block text-xs font-medium text-slate-700">
              Max Samples
            </label>
            <select
              id="max-samples-select"
              value={String(maxSamples)}
              onChange={(e) =>
                onChangeMaxSamples(e.target.value === 'auto' ? 'auto' : Number(e.target.value))
              }
              className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
            >
              <option value="auto">auto (256)</option>
              <option value="64">64</option>
              <option value="128">128</option>
              <option value="256">256</option>
              <option value="512">512</option>
            </select>
          </div>

          <div className="space-y-1.5">
            <label htmlFor="random-seed-input" className="block text-xs font-medium text-slate-700">
              Random Seed
            </label>
            <input
              id="random-seed-input"
              type="number"
              min={0}
              max={99999}
              step={1}
              value={randomState}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (Number.isFinite(parsed)) onChangeRandomState(parsed);
              }}
              className="w-full h-9 px-2.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
            />
          </div>
        </div>
      </div>

      {/* Section 3: Plot Axes & Feature Selection */}
      <div className="p-5 space-y-4">
        <h2 className="text-sm font-semibold text-slate-900">Axes & Model Features</h2>

        <div className="grid grid-cols-1 gap-2.5">
          <div className="space-y-1">
            <label htmlFor="x-axis-select" className="block text-xs font-medium text-slate-600">
              X-Axis Feature
            </label>
            <select
              id="x-axis-select"
              value={xCol}
              onChange={(e) => onChangeXCol(e.target.value)}
              className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
            >
              {numericColumns.map((col) => (
                <option key={col} value={col}>
                  {formatColLabel(col)}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1">
            <label htmlFor="y-axis-select" className="block text-xs font-medium text-slate-600">
              Y-Axis Feature
            </label>
            <select
              id="y-axis-select"
              value={yCol}
              onChange={(e) => onChangeYCol(e.target.value)}
              className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
            >
              {numericColumns.map((col) => (
                <option key={col} value={col}>
                  {formatColLabel(col)}
                </option>
              ))}
            </select>
          </div>

          {showZCol && numericColumns.length >= 3 && (
            <div className="space-y-1">
              <label htmlFor="z-axis-select" className="block text-xs font-medium text-slate-600">
                Z-Axis Feature (3D)
              </label>
              <select
                id="z-axis-select"
                value={zCol}
                onChange={(e) => onChangeZCol(e.target.value)}
                className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
              >
                {numericColumns.map((col) => (
                  <option key={col} value={col}>
                    {formatColLabel(col)}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        <label className="flex items-center gap-2.5 text-xs text-slate-700 cursor-pointer pt-1">
          <input
            type="checkbox"
            checked={showContour}
            onChange={(e) => onToggleContour(e.target.checked)}
            className="w-4 h-4 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
          />
          <span>Show 2D decision boundary contour</span>
        </label>

        <div className="pt-2 border-t border-slate-200 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-700">Features Used by Model</span>
            <span className="font-mono tabular-nums text-[11px] text-slate-500">
              {selectedFeatures.length}/{numericColumns.length}
            </span>
          </div>
          <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
            {numericColumns.map((col) => {
              const checked = selectedFeatures.includes(col);
              const isOnlyOneLeft = checked && selectedFeatures.length === 1;
              return (
                <label
                  key={col}
                  className={`flex items-center gap-2.5 text-xs ${
                    isOnlyOneLeft ? 'text-slate-400 cursor-not-allowed' : 'text-slate-700 cursor-pointer'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={isOnlyOneLeft}
                    onChange={() => onToggleFeature(col)}
                    className="w-3.5 h-3.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
                  />
                  <span className="truncate font-mono text-[11px]">{col}</span>
                </label>
              );
            })}
          </div>
        </div>
      </div>
    </aside>
  );
}
