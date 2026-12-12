import type {
  AnalysisResponse,
  AnalyzedPoint,
  ContaminationSetting,
  DecisionGrid,
  FeatureSummary,
} from './types.ts';

interface ITreeNode {
  isLeaf: boolean;
  size: number;
  splitFeature: number;
  splitValue: number;
  left: ITreeNode | null;
  right: ITreeNode | null;
}

const EULER_MASCHERONI = 0.5772156649015329;

/**
 * Average path length of unsuccessful search in a Binary Search Tree
 * (Liu, Ting, & Zhou, 2008 — "Isolation Forest").
 */
export function averagePathLengthFactor(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2 * (Math.log(n - 1) + EULER_MASCHERONI) - (2 * (n - 1)) / n;
}

function createMulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildITree(
  X: number[][],
  indices: number[],
  currentDepth: number,
  heightLimit: number,
  nFeatures: number,
  rand: () => number,
): ITreeNode {
  const size = indices.length;
  if (currentDepth >= heightLimit || size <= 1) {
    return {
      isLeaf: true,
      size,
      splitFeature: -1,
      splitValue: 0,
      left: null,
      right: null,
    };
  }

  // Try candidate features in random order until we find one with non-zero variance in this node
  const featureOrder = Array.from({ length: nFeatures }, (_, i) => i);
  for (let i = nFeatures - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [featureOrder[i], featureOrder[j]] = [featureOrder[j], featureOrder[i]];
  }

  let chosenFeature = -1;
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (const f of featureOrder) {
    let fMin = Infinity;
    let fMax = -Infinity;
    for (let k = 0; k < size; k++) {
      const val = X[indices[k]][f];
      if (val < fMin) fMin = val;
      if (val > fMax) fMax = val;
    }
    if (fMax > fMin) {
      chosenFeature = f;
      minVal = fMin;
      maxVal = fMax;
      break;
    }
  }

  if (chosenFeature === -1) {
    return {
      isLeaf: true,
      size,
      splitFeature: -1,
      splitValue: 0,
      left: null,
      right: null,
    };
  }

  const splitValue = minVal + rand() * (maxVal - minVal);
  const leftIndices: number[] = [];
  const rightIndices: number[] = [];

  for (let k = 0; k < size; k++) {
    const idx = indices[k];
    if (X[idx][chosenFeature] < splitValue) {
      leftIndices.push(idx);
    } else {
      rightIndices.push(idx);
    }
  }

  // Degenerate split safeguard (floating-point edge case)
  if (leftIndices.length === 0 || rightIndices.length === 0) {
    return {
      isLeaf: true,
      size,
      splitFeature: -1,
      splitValue: 0,
      left: null,
      right: null,
    };
  }

  return {
    isLeaf: false,
    size,
    splitFeature: chosenFeature,
    splitValue,
    left: buildITree(X, leftIndices, currentDepth + 1, heightLimit, nFeatures, rand),
    right: buildITree(X, rightIndices, currentDepth + 1, heightLimit, nFeatures, rand),
  };
}

function pathLength(point: number[], node: ITreeNode, currentDepth: number): number {
  if (node.isLeaf || node.left === null || node.right === null) {
    return currentDepth + averagePathLengthFactor(node.size);
  }
  if (point[node.splitFeature] < node.splitValue) {
    return pathLength(point, node.left, currentDepth + 1);
  }
  return pathLength(point, node.right, currentDepth + 1);
}

/**
 * Computes linear-interpolated percentile (matching numpy.percentile default).
 */
function percentile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const clamped = Math.max(0, Math.min(100, q));
  const pos = (clamped / 100) * (sorted.length - 1);
  const lower = Math.floor(pos);
  const upper = Math.ceil(pos);
  const weight = pos - lower;
  return sorted[lower] * (1 - weight) + sorted[upper] * weight;
}

export interface RunIsolationForestInput {
  datasetName: string;
  allColumns: string[];
  numericColumns: string[];
  rows: Record<string, string | number>[];
  selectedFeatures: string[];
  xCol: string;
  yCol: string;
  contamination: ContaminationSetting;
  nEstimators: number;
  maxSamples: number | 'auto';
  randomState: number;
  includeGrid: boolean;
}

export function runIsolationForestAnalysis(input: RunIsolationForestInput): AnalysisResponse {
  const startTime = performance.now();

  const validFeatures = input.selectedFeatures.filter((f) => input.numericColumns.includes(f));
  const usedFeatures =
    validFeatures.length >= 1 ? validFeatures : input.numericColumns.slice(0, 2);

  const xCol = input.numericColumns.includes(input.xCol) ? input.xCol : usedFeatures[0];
  const yCol = input.numericColumns.includes(input.yCol)
    ? input.yCol
    : usedFeatures[1] ?? input.numericColumns.find((c) => c !== xCol) ?? xCol;

  // Filter rows that have finite numeric values for all used features + xCol/yCol
  const requiredNumeric = Array.from(new Set([...usedFeatures, xCol, yCol]));
  const cleanRows: Array<{
    originalIndex: number;
    values: Record<string, string | number>;
    numericValues: Record<string, number>;
    featureVector: number[];
  }> = [];

  for (let i = 0; i < input.rows.length; i++) {
    const row = input.rows[i];
    let valid = true;
    for (const col of requiredNumeric) {
      const v = row[col];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        valid = false;
        break;
      }
    }
    if (!valid) continue;

    const numericValues: Record<string, number> = {};
    for (const col of input.numericColumns) {
      const v = row[col];
      if (typeof v === 'number' && Number.isFinite(v)) {
        numericValues[col] = v;
      }
    }

    cleanRows.push({
      originalIndex: i + 1,
      values: row,
      numericValues,
      featureVector: usedFeatures.map((col) => row[col] as number),
    });
  }

  const nSamples = cleanRows.length;
  if (nSamples < 5) {
    throw new Error('At least 5 complete numeric rows are required to run Isolation Forest.');
  }

  // Clamp model hyperparameters safely
  const nEstimators = Math.max(10, Math.min(500, Math.round(input.nEstimators)));
  const resolvedMaxSamples =
    input.maxSamples === 'auto'
      ? Math.min(256, nSamples)
      : Math.max(16, Math.min(nSamples, Math.round(input.maxSamples)));
  const randomState = Number.isFinite(input.randomState) ? Math.floor(input.randomState) : 42;
  const heightLimit = Math.ceil(Math.log2(Math.max(2, resolvedMaxSamples)));

  const X = cleanRows.map((r) => r.featureVector);
  const rand = createMulberry32(randomState);
  const allIndices = Array.from({ length: nSamples }, (_, i) => i);

  // Train ensemble of Isolation Trees
  const trees: ITreeNode[] = [];
  for (let t = 0; t < nEstimators; t++) {
    // Partial Fisher-Yates subsample of size resolvedMaxSamples
    const pool = allIndices.slice();
    for (let i = 0; i < resolvedMaxSamples; i++) {
      const j = i + Math.floor(rand() * (nSamples - i));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    const subsample = pool.slice(0, resolvedMaxSamples);
    trees.push(buildITree(X, subsample, 0, heightLimit, usedFeatures.length, rand));
  }

  const cFactor = averagePathLengthFactor(resolvedMaxSamples);

  const scoreVector = (vec: number[]): { avgDepth: number; anomalyScore: number; scoreSample: number } => {
    let totalDepth = 0;
    for (let t = 0; t < nEstimators; t++) {
      totalDepth += pathLength(vec, trees[t], 0);
    }
    const avgDepth = totalDepth / nEstimators;
    const anomalyScore = cFactor > 0 ? Math.pow(2, -avgDepth / cFactor) : 0.5;
    // scikit-learn score_samples = -2^(-E(h(x))/c(n)), in [-1, 0)
    const scoreSample = -anomalyScore;
    return { avgDepth, anomalyScore, scoreSample };
  };

  const rawScores = X.map((vec) => scoreVector(vec));
  const scoreSamples = rawScores.map((s) => s.scoreSample);

  // Offset calculation matching scikit-learn IsolationForest
  let offset = -0.5;
  if (input.contamination !== 'auto') {
    const clampedContam = Math.max(0.001, Math.min(0.5, input.contamination));
    const sortedScoreSamples = [...scoreSamples].sort((a, b) => a - b);
    offset = percentile(sortedScoreSamples, 100 * clampedContam);
  }
  const thresholdScore = -offset;

  let anomalyCount = 0;
  let scoreSum = 0;
  let maxAnomalyScore = 0;

  const points: AnalyzedPoint[] = cleanRows.map((row, idx) => {
    const { avgDepth, anomalyScore, scoreSample } = rawScores[idx];
    const decisionScore = scoreSample - offset;
    const label: 1 | -1 = decisionScore < 0 ? -1 : 1;
    if (label === -1) anomalyCount++;
    scoreSum += anomalyScore;
    if (anomalyScore > maxAnomalyScore) maxAnomalyScore = anomalyScore;

    return {
      index: row.originalIndex,
      values: row.values,
      numericValues: row.numericValues,
      avgPathLength: Number(avgDepth.toFixed(4)),
      anomalyScore: Number(anomalyScore.toFixed(4)),
      decisionScore: Number(decisionScore.toFixed(4)),
      label,
    };
  });

  // Compute summary stats per numeric column
  const featureStats: FeatureSummary[] = input.numericColumns.map((col) => {
    const vals = cleanRows
      .map((r) => r.numericValues[col])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
      .sort((a, b) => a - b);

    if (vals.length === 0) {
      return { name: col, min: 0, max: 0, mean: 0, median: 0, std: 0 };
    }

    const mean = vals.reduce((acc, v) => acc + v, 0) / vals.length;
    const variance = vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / vals.length;
    return {
      name: col,
      min: vals[0],
      max: vals[vals.length - 1],
      mean: Number(mean.toFixed(4)),
      median: Number(percentile(vals, 50).toFixed(4)),
      std: Number(Math.sqrt(variance).toFixed(4)),
    };
  });

  // Optional 2D decision boundary grid over (xCol, yCol) when both are in usedFeatures
  let decisionGrid: DecisionGrid | null = null;
  const xFeatureIdx = usedFeatures.indexOf(xCol);
  const yFeatureIdx = usedFeatures.indexOf(yCol);

  if (input.includeGrid && xFeatureIdx !== -1 && yFeatureIdx !== -1 && xCol !== yCol) {
    const gridSteps = 34;
    const xStat = featureStats.find((s) => s.name === xCol);
    const yStat = featureStats.find((s) => s.name === yCol);
    const medians = usedFeatures.map((f) => featureStats.find((s) => s.name === f)?.median ?? 0);

    if (xStat && yStat && xStat.max > xStat.min && yStat.max > yStat.min) {
      const xPad = (xStat.max - xStat.min) * 0.08;
      const yPad = (yStat.max - yStat.min) * 0.08;
      const xMin = xStat.min - xPad;
      const xMax = xStat.max + xPad;
      const yMin = yStat.min - yPad;
      const yMax = yStat.max + yPad;

      const xValues = Array.from(
        { length: gridSteps },
        (_, i) => Number((xMin + (i / (gridSteps - 1)) * (xMax - xMin)).toFixed(4)),
      );
      const yValues = Array.from(
        { length: gridSteps },
        (_, i) => Number((yMin + (i / (gridSteps - 1)) * (yMax - yMin)).toFixed(4)),
      );

      const probe = medians.slice();
      const zScores: number[][] = [];

      for (let yi = 0; yi < gridSteps; yi++) {
        const rowZ: number[] = [];
        probe[yFeatureIdx] = yValues[yi];
        for (let xi = 0; xi < gridSteps; xi++) {
          probe[xFeatureIdx] = xValues[xi];
          const { scoreSample } = scoreVector(probe);
          rowZ.push(Number((scoreSample - offset).toFixed(4)));
        }
        zScores.push(rowZ);
      }

      decisionGrid = {
        xCol,
        yCol,
        xValues,
        yValues,
        zScores,
      };
    }
  }

  const computeTimeMs = Number((performance.now() - startTime).toFixed(1));

  return {
    datasetName: input.datasetName,
    rowCount: nSamples,
    droppedRows: input.rows.length - nSamples,
    allColumns: input.allColumns,
    numericColumns: input.numericColumns,
    usedFeatures,
    xCol,
    yCol,
    params: {
      contamination: input.contamination,
      effectiveContamination: Number((anomalyCount / nSamples).toFixed(4)),
      nEstimators,
      maxSamples: resolvedMaxSamples,
      randomState,
    },
    summary: {
      anomalyCount,
      inlierCount: nSamples - anomalyCount,
      anomalyRate: Number(((anomalyCount / nSamples) * 100).toFixed(2)),
      thresholdScore: Number(thresholdScore.toFixed(4)),
      offset: Number(offset.toFixed(4)),
      meanAnomalyScore: Number((scoreSum / nSamples).toFixed(4)),
      maxAnomalyScore: Number(maxAnomalyScore.toFixed(4)),
      computeTimeMs,
    },
    featureStats,
    points,
    decisionGrid,
  };
}
