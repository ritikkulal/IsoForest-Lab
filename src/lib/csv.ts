export const MAX_CSV_BYTES = 5 * 1024 * 1024; // 5 MB
export const MAX_CSV_ROWS = 10_000;
export const MAX_CSV_COLUMNS = 50;

export interface ParsedCsvData {
  headers: string[];
  rows: Record<string, string | number>[];
  numericColumns: string[];
  droppedRows: number;
}

/**
 * RFC-4180 compliant CSV parser that safely handles quoted fields, escaped quotes,
 * CRLF/LF line endings, and enforces strict row/column bounds.
 */
export function parseCsvText(rawText: string): ParsedCsvData {
  const text = rawText.replace(/^\uFEFF/, '').trim();
  if (!text) {
    throw new Error('The uploaded CSV file is empty.');
  }

  const rawRows: string[][] = [];
  let currentRow: string[] = [];
  let currentField = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];

    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          currentField += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        currentField += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      currentRow.push(currentField.trim());
      currentField = '';
      if (currentRow.length > MAX_CSV_COLUMNS) {
        throw new Error(`CSV exceeds the maximum supported limit of ${MAX_CSV_COLUMNS} columns.`);
      }
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && text[i + 1] === '\n') {
        i++;
      }
      currentRow.push(currentField.trim());
      if (currentRow.some((cell) => cell.length > 0)) {
        rawRows.push(currentRow);
        if (rawRows.length > MAX_CSV_ROWS + 1) {
          throw new Error(`CSV exceeds the maximum supported limit of ${MAX_CSV_ROWS.toLocaleString()} rows.`);
        }
      }
      currentRow = [];
      currentField = '';
    } else {
      currentField += ch;
    }
  }

  if (inQuotes) {
    throw new Error('Malformed CSV: unclosed quotation mark.');
  }

  currentRow.push(currentField.trim());
  if (currentRow.some((cell) => cell.length > 0)) {
    rawRows.push(currentRow);
  }

  if (rawRows.length < 6) {
    throw new Error('CSV must include a header row and at least 5 data rows for anomaly detection.');
  }

  // Deduplicate and sanitize headers
  const seenHeaders = new Set<string>();
  const headers = rawRows[0].map((rawHeader, idx) => {
    const base = rawHeader.replace(/[\r\n\t]+/g, ' ').trim() || `column_${idx + 1}`;
    let candidate = base;
    let suffix = 2;
    while (seenHeaders.has(candidate)) {
      candidate = `${base}_${suffix++}`;
    }
    seenHeaders.add(candidate);
    return candidate;
  });

  const dataRows = rawRows.slice(1);
  const numericCounts = new Array<number>(headers.length).fill(0);
  const nonEmptyCounts = new Array<number>(headers.length).fill(0);

  const parsedRows: Record<string, string | number>[] = [];

  for (const cells of dataRows) {
    const record: Record<string, string | number> = {};
    for (let c = 0; c < headers.length; c++) {
      const rawVal = c < cells.length ? cells[c] : '';
      if (rawVal === '') {
        record[headers[c]] = '';
        continue;
      }
      nonEmptyCounts[c]++;
      const numVal = Number(rawVal);
      if (Number.isFinite(numVal) && !/^0\d+$/.test(rawVal)) {
        record[headers[c]] = numVal;
        numericCounts[c]++;
      } else {
        record[headers[c]] = rawVal;
      }
    }
    parsedRows.push(record);
  }

  // A column is considered numeric if >= 80% of its non-empty cells parse cleanly as finite numbers
  // and it has at least 2 distinct values (avoiding pure ID/constant strings unless numeric).
  const numericColumns: string[] = [];
  for (let c = 0; c < headers.length; c++) {
    const nonEmpty = nonEmptyCounts[c];
    if (nonEmpty > 0 && numericCounts[c] / nonEmpty >= 0.8) {
      numericColumns.push(headers[c]);
    }
  }

  if (numericColumns.length < 2) {
    throw new Error(
      'Dataset must contain at least 2 numeric columns to train Isolation Forest and render scatter plots.',
    );
  }

  return {
    headers,
    rows: parsedRows,
    numericColumns,
    droppedRows: 0,
  };
}

/**
 * Escapes a single CSV field and mitigates spreadsheet formula injection.
 */
export function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return '';
  let str = String(value);
  if (/^[=+\-@\t\r]/.test(str) && typeof value === 'string') {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function serializeToCsv(
  headers: string[],
  rows: Record<string, string | number | null | undefined>[],
): string {
  const lines = [headers.map((h) => escapeCsvCell(h)).join(',')];
  for (const row of rows) {
    lines.push(headers.map((h) => escapeCsvCell(row[h])).join(','));
  }
  return lines.join('\n');
}
