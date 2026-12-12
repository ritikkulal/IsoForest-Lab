import { serializeToCsv } from './csv.ts';
import type { DatasetMetadata } from './types.ts';

interface GeneratedDataset {
  meta: DatasetMetadata;
  headers: string[];
  rows: Record<string, string | number>[];
}

function createPrng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalRandom(rand: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-12, rand());
  const u2 = rand();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * std;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

function buildCreditFraudDataset(): GeneratedDataset {
  const rand = createPrng(1042);
  const headers = [
    'transaction_id',
    'amount_usd',
    'minutes_since_prev',
    'distance_km',
    'merchant_risk_index',
  ];
  const rows: Record<string, string | number>[] = [];

  // 225 normal cardholder transactions across two daily spending clusters
  for (let i = 0; i < 225; i++) {
    const isRetailCluster = i < 155;
    const amount = isRetailCluster
      ? Math.max(4, normalRandom(rand, 58, 24))
      : Math.max(85, normalRandom(rand, 185, 42));
    const minutes = isRetailCluster
      ? Math.max(8, normalRandom(rand, 145, 58))
      : Math.max(30, normalRandom(rand, 310, 85));
    const distance = Math.max(0.4, normalRandom(rand, 9.5, 5.2));
    const risk = Math.min(0.62, Math.max(0.05, normalRandom(rand, 0.22, 0.08)));

    rows.push({
      transaction_id: `TX-${String(i + 1).padStart(4, '0')}`,
      amount_usd: round2(amount),
      minutes_since_prev: round2(minutes),
      distance_km: round2(distance),
      merchant_risk_index: round2(risk),
    });
  }

  // 15 realistic fraud anomalies (card-not-present spikes, velocity bursts, impossible travel)
  const anomalySpecs: Array<[number, number, number, number]> = [
    [612.4, 2.1, 412.0, 0.89],
    [548.9, 1.4, 368.5, 0.84],
    [724.0, 3.8, 520.2, 0.92],
    [485.5, 0.9, 290.4, 0.78],
    [668.2, 4.2, 488.0, 0.91],
    [590.1, 18.5, 610.3, 0.87],
    [432.8, 1.8, 184.2, 0.81],
    [762.5, 11.2, 445.0, 0.95],
    [518.0, 2.7, 332.8, 0.83],
    [388.4, 0.6, 540.1, 0.79],
    [640.7, 520.0, 495.4, 0.88],
    [14.2, 0.3, 742.6, 0.93],
    [695.0, 6.4, 275.9, 0.86],
    [462.3, 495.0, 390.2, 0.82],
    [580.6, 1.1, 622.0, 0.9],
  ];

  anomalySpecs.forEach(([amount, minutes, distance, risk], idx) => {
    rows.push({
      transaction_id: `TX-${String(226 + idx).padStart(4, '0')}`,
      amount_usd: amount,
      minutes_since_prev: minutes,
      distance_km: distance,
      merchant_risk_index: risk,
    });
  });

  // Deterministic shuffle so anomalies are interspersed naturally
  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [rows[i], rows[j]] = [rows[j], rows[i]];
  }

  return {
    meta: {
      id: 'credit-fraud',
      name: 'Credit Card Transactions',
      domain: 'Fraud Detection',
      description:
        'Cardholder purchases featuring normal retail clusters alongside velocity-burst and high-distance fraudulent outliers.',
      rowCount: rows.length,
      numericColumns: ['amount_usd', 'minutes_since_prev', 'distance_km', 'merchant_risk_index'],
      defaultX: 'amount_usd',
      defaultY: 'distance_km',
      defaultZ: 'merchant_risk_index',
      recommendedContamination: 0.06,
    },
    headers,
    rows,
  };
}

function buildNetworkIntrusionDataset(): GeneratedDataset {
  const rand = createPrng(2088);
  const headers = [
    'flow_id',
    'packets_per_sec',
    'avg_payload_bytes',
    'failed_auth_count',
    'session_duration_s',
  ];
  const rows: Record<string, string | number>[] = [];

  // 242 baseline corporate network flows (web API + internal RPC)
  for (let i = 0; i < 242; i++) {
    const isApiTraffic = i < 160;
    const pps = isApiTraffic
      ? Math.max(12, normalRandom(rand, 85, 22))
      : Math.max(40, normalRandom(rand, 165, 30));
    const payload = isApiTraffic
      ? Math.max(120, normalRandom(rand, 520, 110))
      : Math.max(600, normalRandom(rand, 1120, 145));
    const failedAuth = Math.max(0, Math.round(Math.abs(normalRandom(rand, 0.4, 0.8))));
    const duration = Math.max(1.5, normalRandom(rand, 42, 16));

    rows.push({
      flow_id: `FL-${String(i + 1).padStart(4, '0')}`,
      packets_per_sec: round2(pps),
      avg_payload_bytes: round2(payload),
      failed_auth_count: failedAuth,
      session_duration_s: round2(duration),
    });
  }

  // 18 network intrusion anomalies (SYN flood, credential stuffing, data exfiltration)
  const anomalies: Array<[number, number, number, number]> = [
    [485.2, 64.0, 2, 4.2],
    [542.8, 58.0, 1, 3.1],
    [610.5, 72.0, 0, 2.8],
    [438.0, 88.0, 4, 6.5],
    [515.4, 62.0, 1, 3.9],
    [392.1, 95.0, 3, 5.1],
    [124.0, 1850.0, 0, 198.4],
    [142.5, 1940.0, 1, 224.0],
    [118.2, 1785.0, 0, 182.6],
    [155.8, 2040.0, 0, 241.5],
    [98.4, 1690.0, 0, 175.2],
    [228.0, 310.0, 24, 18.4],
    [265.4, 290.0, 31, 14.2],
    [194.2, 340.0, 19, 22.0],
    [248.7, 275.0, 28, 16.5],
    [580.0, 1420.0, 14, 154.0],
    [462.3, 152.0, 22, 9.8],
    [340.5, 1890.0, 11, 210.3],
  ];

  anomalies.forEach(([pps, payload, failedAuth, duration], idx) => {
    rows.push({
      flow_id: `FL-${String(243 + idx).padStart(4, '0')}`,
      packets_per_sec: pps,
      avg_payload_bytes: payload,
      failed_auth_count: failedAuth,
      session_duration_s: duration,
    });
  });

  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [rows[i], rows[j]] = [rows[j], rows[i]];
  }

  return {
    meta: {
      id: 'network-intrusion',
      name: 'Network Traffic Telemetry',
      domain: 'Network Security',
      description:
        'Enterprise flow logs capturing packet rates, payload sizes, and auth failures with flood and exfiltration anomalies.',
      rowCount: rows.length,
      numericColumns: [
        'packets_per_sec',
        'avg_payload_bytes',
        'failed_auth_count',
        'session_duration_s',
      ],
      defaultX: 'packets_per_sec',
      defaultY: 'avg_payload_bytes',
      defaultZ: 'failed_auth_count',
      recommendedContamination: 0.07,
    },
    headers,
    rows,
  };
}

function buildManufacturingQcDataset(): GeneratedDataset {
  const rand = createPrng(3117);
  const headers = [
    'unit_batch',
    'bearing_temp_c',
    'vibration_rms_mms',
    'spindle_torque_nm',
    'acoustic_db',
  ];
  const rows: Record<string, string | number>[] = [];

  // 206 in-spec CNC spindle cycles
  for (let i = 0; i < 206; i++) {
    const temp = normalRandom(rand, 54.2, 2.8);
    const vib = Math.max(0.25, normalRandom(rand, 1.45, 0.24) + (temp - 54.2) * 0.03);
    const torque = Math.max(18, normalRandom(rand, 42.5, 3.6));
    const acoustic = Math.max(52, normalRandom(rand, 64.0, 2.2));

    rows.push({
      unit_batch: `CNC-${String(i + 1).padStart(4, '0')}`,
      bearing_temp_c: round2(temp),
      vibration_rms_mms: round2(vib),
      spindle_torque_nm: round2(torque),
      acoustic_db: round2(acoustic),
    });
  }

  // 14 quality-control faults (bearing misalignment, lubrication starvation, tool chatter)
  const faults: Array<[number, number, number, number]> = [
    [71.4, 3.42, 58.2, 79.4],
    [74.8, 3.85, 61.5, 82.1],
    [68.9, 3.12, 55.4, 76.8],
    [76.2, 4.18, 64.0, 84.5],
    [66.5, 2.94, 52.8, 74.2],
    [72.1, 3.56, 59.1, 80.3],
    [55.8, 3.64, 43.2, 78.6],
    [53.4, 3.28, 41.9, 76.1],
    [70.2, 1.52, 62.4, 75.5],
    [73.5, 1.68, 65.1, 77.9],
    [41.2, 0.32, 19.4, 51.8],
    [42.8, 0.28, 21.1, 52.4],
    [69.4, 3.31, 57.6, 79.0],
    [78.0, 4.42, 66.8, 86.2],
  ];

  faults.forEach(([temp, vib, torque, acoustic], idx) => {
    rows.push({
      unit_batch: `CNC-${String(207 + idx).padStart(4, '0')}`,
      bearing_temp_c: temp,
      vibration_rms_mms: vib,
      spindle_torque_nm: torque,
      acoustic_db: acoustic,
    });
  });

  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [rows[i], rows[j]] = [rows[j], rows[i]];
  }

  return {
    meta: {
      id: 'manufacturing-qc',
      name: 'CNC Spindle Quality Control',
      domain: 'Quality Control',
      description:
        'Precision machining sensor readings monitoring bearing temperature, RMS vibration, torque, and acoustic output.',
      rowCount: rows.length,
      numericColumns: ['bearing_temp_c', 'vibration_rms_mms', 'spindle_torque_nm', 'acoustic_db'],
      defaultX: 'bearing_temp_c',
      defaultY: 'vibration_rms_mms',
      defaultZ: 'spindle_torque_nm',
      recommendedContamination: 0.06,
    },
    headers,
    rows,
  };
}

const DATASET_REGISTRY: Record<string, GeneratedDataset> = {
  'credit-fraud': buildCreditFraudDataset(),
  'network-intrusion': buildNetworkIntrusionDataset(),
  'manufacturing-qc': buildManufacturingQcDataset(),
};

export const ALLOWED_DATASET_IDS = Object.keys(DATASET_REGISTRY);

export function listSampleDatasets(): DatasetMetadata[] {
  return Object.values(DATASET_REGISTRY).map((d) => d.meta);
}

export function getSampleDataset(id: string): GeneratedDataset | null {
  if (!Object.prototype.hasOwnProperty.call(DATASET_REGISTRY, id)) {
    return null;
  }
  return DATASET_REGISTRY[id];
}

export function getSampleDatasetCsv(id: string): string | null {
  const dataset = getSampleDataset(id);
  if (!dataset) return null;
  return serializeToCsv(dataset.headers, dataset.rows);
}
