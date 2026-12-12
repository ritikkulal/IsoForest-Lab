export type ContaminationSetting = 'auto' | number;

export interface DatasetMetadata {
  id: string;
  name: string;
  domain: string;
  description: string;
  rowCount: number;
  numericColumns: string[];
  defaultX: string;
  defaultY: string;
  defaultZ?: string;
  recommendedContamination: number;
}

export interface IsolationForestParams {
  contamination: ContaminationSetting;
  nEstimators: number;
  maxSamples: number | 'auto';
  randomState: number;
  selectedFeatures: string[];
  xCol: string;
  yCol: string;
  includeGrid: boolean;
}

export interface AnalyzedPoint {
  index: number;
  values: Record<string, string | number>;
  numericValues: Record<string, number>;
  avgPathLength: number;
  anomalyScore: number; // Liu et al. s(x, n) in (0, 1], higher = more anomalous
  decisionScore: number; // scikit-learn decision_function: < 0 means anomaly
  label: 1 | -1; // 1 = normal inlier, -1 = anomaly
}

export interface DecisionGrid {
  xCol: string;
  yCol: string;
  xValues: number[];
  yValues: number[];
  /** 2D matrix z[rowY][colX] containing decision_score (negative = anomaly region) */
  zScores: number[][];
}

export interface FeatureSummary {
  name: string;
  min: number;
  max: number;
  mean: number;
  median: number;
  std: number;
}

export interface AnalysisResponse {
  datasetName: string;
  rowCount: number;
  droppedRows: number;
  allColumns: string[];
  numericColumns: string[];
  usedFeatures: string[];
  xCol: string;
  yCol: string;
  params: {
    contamination: ContaminationSetting;
    effectiveContamination: number;
    nEstimators: number;
    maxSamples: number;
    randomState: number;
  };
  summary: {
    anomalyCount: number;
    inlierCount: number;
    anomalyRate: number;
    thresholdScore: number; // anomalyScore cutoff above which points are flagged
    offset: number; // scikit-learn offset_ (-thresholdScore)
    meanAnomalyScore: number;
    maxAnomalyScore: number;
    computeTimeMs: number;
  };
  featureStats: FeatureSummary[];
  points: AnalyzedPoint[];
  decisionGrid: DecisionGrid | null;
}
