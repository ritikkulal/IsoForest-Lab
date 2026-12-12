import express from 'express';
import type { NextFunction, Request, Response } from 'express';
import multer from 'multer';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MAX_CSV_BYTES, parseCsvText } from './src/lib/csv.ts';
import { runIsolationForestAnalysis } from './src/lib/isolationForest.ts';
import {
  ALLOWED_DATASET_IDS,
  getSampleDataset,
  getSampleDatasetCsv,
  listSampleDatasets,
} from './src/lib/sampleDatasets.ts';
import type { ContaminationSetting } from './src/lib/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_CSV_BYTES,
    files: 1,
  },
  fileFilter: (_req, file, cb) => {
    const lowerName = (file.originalname || '').toLowerCase();
    const isCsvName = lowerName.endsWith('.csv') || lowerName.endsWith('.txt');
    const isTextMime =
      file.mimetype === 'text/csv' ||
      file.mimetype === 'application/csv' ||
      file.mimetype === 'text/plain' ||
      file.mimetype === 'application/vnd.ms-excel' ||
      file.mimetype === 'application/octet-stream';

    if (isCsvName || isTextMime) {
      cb(null, true);
    } else {
      cb(new Error('Only CSV files (.csv) are supported.'));
    }
  },
});

function parseContamination(raw: unknown): ContaminationSetting {
  if (raw === undefined || raw === null || raw === '' || raw === 'auto') {
    return 'auto';
  }
  const num = Number(raw);
  if (!Number.isFinite(num) || num <= 0 || num > 0.5) {
    throw new Error('Contamination must be "auto" or a number between 0.001 and 0.50.');
  }
  return Math.max(0.001, Math.min(0.5, num));
}

function parseMaxSamples(raw: unknown): number | 'auto' {
  if (raw === undefined || raw === null || raw === '' || raw === 'auto') {
    return 'auto';
  }
  const num = Number(raw);
  if (!Number.isFinite(num) || num < 16 || num > 4096) {
    throw new Error('max_samples must be "auto" or an integer between 16 and 4096.');
  }
  return Math.round(num);
}

function parseFeatureList(raw: unknown): string[] {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.filter((item): item is string => typeof item === 'string' && item.trim().length > 0);
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) return [];
    if (trimmed.startsWith('[')) {
      try {
        const parsed = JSON.parse(trimmed);
        if (Array.isArray(parsed)) {
          return parsed.filter((item): item is string => typeof item === 'string');
        }
      } catch {
        // Fallback to comma-separated list
      }
    }
    return trimmed
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
  }
  return [];
}

function parseBooleanFlag(raw: unknown, fallback: boolean): boolean {
  if (typeof raw === 'boolean') return raw;
  if (typeof raw === 'string') {
    if (raw.toLowerCase() === 'true' || raw === '1') return true;
    if (raw.toLowerCase() === 'false' || raw === '0') return false;
  }
  return fallback;
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '6mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      status: 'ok',
      service: 'isoforest-lab',
      algorithm: 'IsolationForest',
    });
  });

  app.get('/api/datasets', (_req: Request, res: Response) => {
    res.json({
      datasets: listSampleDatasets(),
    });
  });

  app.get('/api/datasets/:id/csv', (req: Request, res: Response) => {
    const datasetId = String(req.params.id || '');
    if (!ALLOWED_DATASET_IDS.includes(datasetId)) {
      res.status(404).json({ error: 'Unknown sample dataset ID.' });
      return;
    }
    const csv = getSampleDatasetCsv(datasetId);
    if (!csv) {
      res.status(404).json({ error: 'Sample dataset not found.' });
      return;
    }
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="${datasetId}.csv"`);
    res.send(csv);
  });

  const handleAnalyze = (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const contamination = parseContamination(body.contamination);
      const nEstimatorsRaw = body.n_estimators ?? body.nEstimators ?? 100;
      const nEstimators = Number(nEstimatorsRaw);
      if (!Number.isFinite(nEstimators) || nEstimators < 10 || nEstimators > 500) {
        res.status(400).json({ error: 'n_estimators must be an integer between 10 and 500.' });
        return;
      }

      const maxSamples = parseMaxSamples(body.max_samples ?? body.maxSamples);
      const randomStateRaw = body.random_state ?? body.randomState ?? 42;
      const randomState = Number(randomStateRaw);
      if (!Number.isFinite(randomState)) {
        res.status(400).json({ error: 'random_state must be a valid integer.' });
        return;
      }

      const requestedFeatures = parseFeatureList(body.features ?? body.selectedFeatures);
      const includeGrid = parseBooleanFlag(body.include_grid ?? body.includeGrid, true);

      let datasetName = 'Uploaded CSV';
      let allColumns: string[] = [];
      let numericColumns: string[] = [];
      let rows: Record<string, string | number>[] = [];
      let defaultX = '';
      let defaultY = '';

      if (req.file) {
        const csvString = req.file.buffer.toString('utf-8');
        const parsed = parseCsvText(csvString);
        datasetName = (req.file.originalname || 'uploaded_dataset.csv').replace(/[^\w.\-\s]/g, '').slice(0, 80);
        allColumns = parsed.headers;
        numericColumns = parsed.numericColumns;
        rows = parsed.rows;
        defaultX = numericColumns[0];
        defaultY = numericColumns[1];
      } else if (typeof body.csvText === 'string' && body.csvText.trim().length > 0) {
        if (Buffer.byteLength(body.csvText, 'utf-8') > MAX_CSV_BYTES) {
          res.status(413).json({ error: 'CSV payload exceeds the 5 MB size limit.' });
          return;
        }
        const parsed = parseCsvText(body.csvText);
        const rawName = typeof body.datasetName === 'string' ? body.datasetName : 'Uploaded CSV';
        datasetName = rawName.replace(/[^\w.\-\s]/g, '').slice(0, 80) || 'Uploaded CSV';
        allColumns = parsed.headers;
        numericColumns = parsed.numericColumns;
        rows = parsed.rows;
        defaultX = numericColumns[0];
        defaultY = numericColumns[1];
      } else {
        const datasetId = String(body.datasetId ?? body.dataset_id ?? 'credit-fraud');
        if (!ALLOWED_DATASET_IDS.includes(datasetId)) {
          res.status(400).json({ error: 'Provide a CSV upload or a valid built-in datasetId.' });
          return;
        }
        const sample = getSampleDataset(datasetId);
        if (!sample) {
          res.status(404).json({ error: 'Sample dataset not found.' });
          return;
        }
        datasetName = sample.meta.name;
        allColumns = sample.headers;
        numericColumns = sample.meta.numericColumns;
        rows = sample.rows;
        defaultX = sample.meta.defaultX;
        defaultY = sample.meta.defaultY;
      }

      const xCol =
        typeof (body.x_col ?? body.xCol) === 'string' &&
        numericColumns.includes(String(body.x_col ?? body.xCol))
          ? String(body.x_col ?? body.xCol)
          : defaultX;

      const yCol =
        typeof (body.y_col ?? body.yCol) === 'string' &&
        numericColumns.includes(String(body.y_col ?? body.yCol))
          ? String(body.y_col ?? body.yCol)
          : defaultY;

      const selectedFeatures =
        requestedFeatures.length > 0
          ? requestedFeatures.filter((f) => numericColumns.includes(f))
          : numericColumns;

      const result = runIsolationForestAnalysis({
        datasetName,
        allColumns,
        numericColumns,
        rows,
        selectedFeatures: selectedFeatures.length > 0 ? selectedFeatures : numericColumns,
        xCol,
        yCol,
        contamination,
        nEstimators: Math.round(nEstimators),
        maxSamples,
        randomState: Math.round(randomState),
        includeGrid,
      });

      res.json(result);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to analyze dataset.';
      res.status(400).json({ error: message });
    }
  };

  app.post('/api/analyze', (req: Request, res: Response, next: NextFunction) => {
    const contentType = req.headers['content-type'] || '';
    if (contentType.includes('multipart/form-data')) {
      upload.single('file')(req, res, (err: unknown) => {
        if (err) {
          if (err instanceof multer.MulterError && err.code === 'LIMIT_FILE_SIZE') {
            res.status(413).json({ error: 'Uploaded CSV exceeds the 5 MB limit.' });
            return;
          }
          const msg = err instanceof Error ? err.message : 'Invalid file upload.';
          res.status(400).json({ error: msg });
          return;
        }
        handleAnalyze(req, res);
      });
      return;
    }
    handleAnalyze(req, res);
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`IsoForest Lab server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
