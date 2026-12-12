import { useEffect, useMemo, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';
import type { AnalysisResponse, AnalyzedPoint } from '../lib/types';

export type ChartMode = 'scatter2d' | 'histogram' | 'scatter3d';

interface PlotlyChartProps {
  analysis: AnalysisResponse;
  chartMode: ChartMode;
  zCol: string;
  showContour: boolean;
  selectedRowIndex: number | null;
  onSelectPoint: (point: AnalyzedPoint | null) => void;
}

function escapeHoverText(val: string | number): string {
  return String(val)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function formatColLabel(col: string): string {
  return col.replace(/_/g, ' ');
}

function getPointIdentifier(point: AnalyzedPoint, allColumns: string[], numericColumns: string[]): string {
  const nonNumericCol = allColumns.find((c) => !numericColumns.includes(c));
  if (nonNumericCol && point.values[nonNumericCol] !== undefined && point.values[nonNumericCol] !== '') {
    return `${escapeHoverText(point.values[nonNumericCol])} (Row #${point.index})`;
  }
  return `Row #${point.index}`;
}

export function PlotlyChart({
  analysis,
  chartMode,
  zCol,
  showContour,
  selectedRowIndex,
  onSelectPoint,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  const pointsByIndex = useMemo(() => {
    const map = new Map<number, AnalyzedPoint>();
    for (const p of analysis.points) {
      map.set(p.index, p);
    }
    return map;
  }, [analysis.points]);

  const { traces, layout } = useMemo<{ traces: Plotly.Data[]; layout: Partial<Plotly.Layout> }>(() => {
    const inliers = analysis.points.filter((p) => p.label === 1);
    const anomalies = analysis.points.filter((p) => p.label === -1);
    const { xCol, yCol } = analysis;

    const baseFont = {
      family: 'IBM Plex Sans, ui-sans-serif, system-ui, sans-serif',
      color: '#334155',
      size: 12,
    };

    if (chartMode === 'histogram') {
      const inlierTrace = {
        type: 'histogram',
        name: `Normal Inliers (${inliers.length})`,
        x: inliers.map((p) => p.anomalyScore),
        opacity: 0.72,
        marker: {
          color: '#2563EB',
          line: { color: '#FFFFFF', width: 0.6 },
        },
        nbinsx: 28,
        hovertemplate: 'Score bin: %{x:.3f}<br>Normal count: %{y}<extra></extra>',
      } as Plotly.Data;

      const anomalyTrace = {
        type: 'histogram',
        name: `Detected Anomalies (${anomalies.length})`,
        x: anomalies.map((p) => p.anomalyScore),
        opacity: 0.85,
        marker: {
          color: '#DC2626',
          line: { color: '#FFFFFF', width: 0.6 },
        },
        nbinsx: 28,
        hovertemplate: 'Score bin: %{x:.3f}<br>Anomaly count: %{y}<extra></extra>',
      } as Plotly.Data;

      const threshold = analysis.summary.thresholdScore;
      return {
        traces: [inlierTrace, anomalyTrace],
        layout: {
          barmode: 'overlay',
          paper_bgcolor: '#FFFFFF',
          plot_bgcolor: '#FFFFFF',
          font: baseFont,
          margin: { l: 58, r: 24, t: 32, b: 56 },
          xaxis: {
            title: { text: 'Isolation Forest Anomaly Score  s(x, n)', standoff: 12 },
            gridcolor: '#F1F5F9',
            zerolinecolor: '#CBD5E1',
            tickfont: { family: 'IBM Plex Mono, monospace', size: 11 },
          },
          yaxis: {
            title: { text: 'Sample Count', standoff: 10 },
            gridcolor: '#F1F5F9',
            zerolinecolor: '#CBD5E1',
            tickfont: { family: 'IBM Plex Mono, monospace', size: 11 },
          },
          legend: {
            orientation: 'h',
            yanchor: 'bottom',
            y: 1.02,
            xanchor: 'left',
            x: 0,
            font: { size: 12 },
          },
          shapes: [
            {
              type: 'line',
              x0: threshold,
              x1: threshold,
              y0: 0,
              y1: 1,
              yref: 'paper',
              line: {
                color: '#D97706',
                width: 2,
                dash: 'dash',
              },
            },
          ],
          annotations: [
            {
              x: threshold,
              y: 1,
              yref: 'paper',
              text: `Threshold ${threshold.toFixed(3)}`,
              showarrow: false,
              xanchor: 'left',
              yanchor: 'top',
              xshift: 6,
              font: {
                family: 'IBM Plex Mono, monospace',
                size: 11,
                color: '#B45309',
              },
              bgcolor: '#FFFBEB',
              bordercolor: '#FDE68A',
              borderwidth: 1,
              borderpad: 4,
            },
          ],
        },
      };
    }

    if (chartMode === 'scatter3d' && analysis.numericColumns.length >= 3) {
      const effectiveZ = analysis.numericColumns.includes(zCol)
        ? zCol
        : analysis.numericColumns.find((c) => c !== xCol && c !== yCol) ?? analysis.numericColumns[2];

      const makeHover3d = (pts: AnalyzedPoint[]) =>
        pts.map((p) => {
          const idLabel = getPointIdentifier(p, analysis.allColumns, analysis.numericColumns);
          return [
            `<b>${idLabel}</b>`,
            `${escapeHoverText(formatColLabel(xCol))}: ${p.numericValues[xCol]}`,
            `${escapeHoverText(formatColLabel(yCol))}: ${p.numericValues[yCol]}`,
            `${escapeHoverText(formatColLabel(effectiveZ))}: ${p.numericValues[effectiveZ]}`,
            `Anomaly Score: ${p.anomalyScore.toFixed(4)}`,
            `Avg Path Length: ${p.avgPathLength.toFixed(2)}`,
            `Status: ${p.label === -1 ? 'Anomaly (-1)' : 'Normal (+1)'}`,
          ].join('<br>');
        });

      const normal3d: Plotly.Data = {
        type: 'scatter3d',
        mode: 'markers',
        name: `Normal Inliers (${inliers.length})`,
        x: inliers.map((p) => p.numericValues[xCol]),
        y: inliers.map((p) => p.numericValues[yCol]),
        z: inliers.map((p) => p.numericValues[effectiveZ]),
        customdata: inliers.map((p) => p.index),
        text: makeHover3d(inliers),
        hovertemplate: '%{text}<extra></extra>',
        marker: {
          size: 4.5,
          color: '#2563EB',
          opacity: 0.65,
          line: { color: '#FFFFFF', width: 0.4 },
        },
      };

      const anomaly3d: Plotly.Data = {
        type: 'scatter3d',
        mode: 'markers',
        name: `Detected Anomalies (${anomalies.length})`,
        x: anomalies.map((p) => p.numericValues[xCol]),
        y: anomalies.map((p) => p.numericValues[yCol]),
        z: anomalies.map((p) => p.numericValues[effectiveZ]),
        customdata: anomalies.map((p) => p.index),
        text: makeHover3d(anomalies),
        hovertemplate: '%{text}<extra></extra>',
        marker: {
          size: 6.5,
          symbol: 'diamond',
          color: '#DC2626',
          opacity: 0.95,
          line: { color: '#FFFFFF', width: 0.8 },
        },
      };

      return {
        traces: [normal3d, anomaly3d],
        layout: {
          paper_bgcolor: '#FFFFFF',
          font: baseFont,
          margin: { l: 0, r: 0, t: 28, b: 0 },
          legend: {
            orientation: 'h',
            yanchor: 'bottom',
            y: 1.0,
            xanchor: 'left',
            x: 0.02,
          },
          scene: {
            xaxis: {
              title: { text: formatColLabel(xCol) },
              gridcolor: '#E2E8F0',
              backgroundcolor: '#F8FAFC',
              showbackground: true,
            },
            yaxis: {
              title: { text: formatColLabel(yCol) },
              gridcolor: '#E2E8F0',
              backgroundcolor: '#F8FAFC',
              showbackground: true,
            },
            zaxis: {
              title: { text: formatColLabel(effectiveZ) },
              gridcolor: '#E2E8F0',
              backgroundcolor: '#F8FAFC',
              showbackground: true,
            },
          },
        },
      };
    }

    // Default: 2D Scatter & Optional Isolation Forest Decision Boundary Contour
    const plotTraces: Plotly.Data[] = [];

    if (showContour && analysis.decisionGrid) {
      const { xValues, yValues, zScores } = analysis.decisionGrid;
      plotTraces.push({
        type: 'contour',
        x: xValues,
        y: yValues,
        z: zScores,
        showscale: false,
        hoverinfo: 'skip',
        contours: {
          coloring: 'fill',
          showlines: true,
        },
        line: {
          color: 'rgba(148, 163, 184, 0.35)',
          width: 0.8,
        },
        colorscale: [
          [0.0, 'rgba(220, 38, 38, 0.16)'],
          [0.45, 'rgba(248, 113, 113, 0.08)'],
          [0.5, 'rgba(255, 255, 255, 0.0)'],
          [1.0, 'rgba(37, 99, 235, 0.08)'],
        ],
        zmid: 0,
      } as Plotly.Data);

      // Zero-level decision boundary isoline
      plotTraces.push({
        type: 'contour',
        x: xValues,
        y: yValues,
        z: zScores,
        showscale: false,
        hoverinfo: 'skip',
        name: 'Decision Boundary',
        contours: {
          coloring: 'none',
          start: 0,
          end: 0,
          size: 1,
        },
        line: {
          color: '#D97706',
          width: 1.75,
          dash: 'dash',
        },
      } as Plotly.Data);
    }

    const makeHover2d = (pts: AnalyzedPoint[]) =>
      pts.map((p) => {
        const idLabel = getPointIdentifier(p, analysis.allColumns, analysis.numericColumns);
        return [
          `<b>${idLabel}</b>`,
          `${escapeHoverText(formatColLabel(xCol))}: ${p.numericValues[xCol]}`,
          `${escapeHoverText(formatColLabel(yCol))}: ${p.numericValues[yCol]}`,
          `Anomaly Score: ${p.anomalyScore.toFixed(4)}`,
          `Decision Function: ${p.decisionScore >= 0 ? '+' : ''}${p.decisionScore.toFixed(4)}`,
          `Avg Path Length: ${p.avgPathLength.toFixed(2)} splits`,
          `Prediction: ${p.label === -1 ? 'Anomaly (-1)' : 'Normal (+1)'}`,
        ].join('<br>');
      });

    plotTraces.push({
      type: 'scattergl',
      mode: 'markers',
      name: `Normal Inliers (${inliers.length})`,
      x: inliers.map((p) => p.numericValues[xCol]),
      y: inliers.map((p) => p.numericValues[yCol]),
      customdata: inliers.map((p) => p.index),
      text: makeHover2d(inliers),
      hovertemplate: '%{text}<extra></extra>',
      marker: {
        size: 7,
        color: '#2563EB',
        opacity: 0.72,
        symbol: 'circle',
        line: { color: '#FFFFFF', width: 0.9 },
      },
    });

    plotTraces.push({
      type: 'scatter',
      mode: 'markers',
      name: `Detected Anomalies (${anomalies.length})`,
      x: anomalies.map((p) => p.numericValues[xCol]),
      y: anomalies.map((p) => p.numericValues[yCol]),
      customdata: anomalies.map((p) => p.index),
      text: makeHover2d(anomalies),
      hovertemplate: '%{text}<extra></extra>',
      marker: {
        size: 10,
        color: '#DC2626',
        opacity: 0.96,
        symbol: 'diamond',
        line: { color: '#FFFFFF', width: 1.4 },
      },
    });

    if (selectedRowIndex !== null) {
      const selected = pointsByIndex.get(selectedRowIndex);
      if (selected) {
        plotTraces.push({
          type: 'scatter',
          mode: 'markers',
          name: `Selected Row #${selected.index}`,
          x: [selected.numericValues[xCol]],
          y: [selected.numericValues[yCol]],
          hoverinfo: 'skip',
          showlegend: false,
          marker: {
            size: 18,
            color: 'rgba(15, 23, 42, 0)',
            symbol: 'circle-open',
            line: { color: '#0F172A', width: 2.5 },
          },
        });
      }
    }

    return {
      traces: plotTraces,
      layout: {
        paper_bgcolor: '#FFFFFF',
        plot_bgcolor: '#FFFFFF',
        font: baseFont,
        hovermode: 'closest',
        margin: { l: 64, r: 24, t: 32, b: 56 },
        xaxis: {
          title: { text: formatColLabel(xCol), standoff: 12 },
          gridcolor: '#F1F5F9',
          zerolinecolor: '#CBD5E1',
          tickfont: { family: 'IBM Plex Mono, monospace', size: 11 },
        },
        yaxis: {
          title: { text: formatColLabel(yCol), standoff: 10 },
          gridcolor: '#F1F5F9',
          zerolinecolor: '#CBD5E1',
          tickfont: { family: 'IBM Plex Mono, monospace', size: 11 },
        },
        legend: {
          orientation: 'h',
          yanchor: 'bottom',
          y: 1.02,
          xanchor: 'left',
          x: 0,
          font: { size: 12 },
        },
      },
    };
  }, [analysis, chartMode, zCol, showContour, selectedRowIndex, pointsByIndex]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const config: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      toImageButtonOptions: {
        format: 'png',
        filename: `isoforest_${analysis.datasetName.toLowerCase().replace(/\s+/g, '_')}`,
        scale: 2,
      },
    };

    void Plotly.react(el, traces, layout, config);

    const handleClick = (eventData: { points?: Array<{ customdata?: unknown }> }) => {
      const clicked = eventData.points?.[0];
      if (!clicked || typeof clicked.customdata !== 'number') return;
      const matched = pointsByIndex.get(clicked.customdata) ?? null;
      onSelectPoint(matched);
    };

    const plotlyEl = el as HTMLDivElement & {
      on?: (event: string, cb: (data: { points?: Array<{ customdata?: unknown }> }) => void) => void;
      removeAllListeners?: (event: string) => void;
    };

    plotlyEl.removeAllListeners?.('plotly_click');
    plotlyEl.on?.('plotly_click', handleClick);

    const resizeObserver = new ResizeObserver(() => {
      Plotly.Plots.resize(el);
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
      plotlyEl.removeAllListeners?.('plotly_click');
    };
  }, [traces, layout, pointsByIndex, onSelectPoint, analysis.datasetName]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el) {
        Plotly.purge(el);
      }
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className="w-full h-[460px] lg:h-[520px] cursor-crosshair"
      aria-label="Interactive Plotly Isolation Forest visualization"
    />
  );
}
