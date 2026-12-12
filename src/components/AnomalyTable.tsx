import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, Search } from 'lucide-react';
import type { AnalysisResponse, AnalyzedPoint } from '../lib/types';

interface AnomalyTableProps {
  analysis: AnalysisResponse;
  selectedRowIndex: number | null;
  onSelectPoint: (point: AnalyzedPoint) => void;
  compact?: boolean;
}

type FilterMode = 'all' | 'anomalies' | 'normal';
type SortDirection = 'asc' | 'desc';

export function AnomalyTable({
  analysis,
  selectedRowIndex,
  onSelectPoint,
  compact = false,
}: AnomalyTableProps) {
  const [filterMode, setFilterMode] = useState<FilterMode>('anomalies');
  const [searchQuery, setSearchQuery] = useState('');
  const [sortBy, setSortBy] = useState<string>('anomalyScore');
  const [sortDir, setSortDir] = useState<SortDirection>('desc');

  const idColumn = useMemo(
    () => analysis.allColumns.find((col) => !analysis.numericColumns.includes(col)) ?? null,
    [analysis.allColumns, analysis.numericColumns],
  );

  const visibleNumericCols = useMemo(
    () => analysis.numericColumns.slice(0, compact ? 4 : 6),
    [analysis.numericColumns, compact],
  );

  const handleSort = (columnKey: string) => {
    if (sortBy === columnKey) {
      setSortDir((prev) => (prev === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortBy(columnKey);
      setSortDir('desc');
    }
  };

  const filteredPoints = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const list = analysis.points.filter((point) => {
      if (filterMode === 'anomalies' && point.label !== -1) return false;
      if (filterMode === 'normal' && point.label !== 1) return false;
      if (!query) return true;
      if (String(point.index).includes(query)) return true;
      return Object.values(point.values).some((val) => String(val).toLowerCase().includes(query));
    });

    list.sort((a, b) => {
      let aVal = 0;
      let bVal = 0;
      if (sortBy === 'index') {
        aVal = a.index;
        bVal = b.index;
      } else if (sortBy === 'anomalyScore') {
        aVal = a.anomalyScore;
        bVal = b.anomalyScore;
      } else if (sortBy === 'avgPathLength') {
        aVal = a.avgPathLength;
        bVal = b.avgPathLength;
      } else {
        aVal = a.numericValues[sortBy] ?? 0;
        bVal = b.numericValues[sortBy] ?? 0;
      }
      return sortDir === 'desc' ? bVal - aVal : aVal - bVal;
    });

    return compact ? list.slice(0, 50) : list.slice(0, 250);
  }, [analysis.points, filterMode, searchQuery, sortBy, sortDir, compact]);

  const renderSortIcon = (key: string) => {
    if (sortBy !== key) return null;
    return sortDir === 'desc' ? (
      <ArrowDown className="w-3 h-3 inline-block ml-1 text-slate-700" aria-hidden="true" />
    ) : (
      <ArrowUp className="w-3 h-3 inline-block ml-1 text-slate-700" aria-hidden="true" />
    );
  };

  return (
    <section className="bg-white border-t border-slate-200">
      <div className="px-6 py-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-200">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Scored Observations</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Showing {filteredPoints.length} of {analysis.rowCount} records · Click any row to highlight on the scatter plot
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search
              className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter rows..."
              aria-label="Filter observations"
              className="h-8 pl-8 pr-3 text-xs bg-slate-50 border border-slate-200 rounded-md text-slate-900 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-blue-600 w-44"
            />
          </div>

          <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-md">
            {(
              [
                ['anomalies', `Anomalies (${analysis.summary.anomalyCount})`],
                ['all', `All (${analysis.rowCount})`],
                ['normal', `Normal (${analysis.summary.inlierCount})`],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                onClick={() => setFilterMode(mode)}
                className={`px-2.5 py-1 text-xs font-medium rounded whitespace-nowrap shrink-0 transition-colors ${
                  filterMode === mode
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50/70 text-[11px] font-semibold text-slate-600">
              <th className="py-2.5 pl-6 pr-3 whitespace-nowrap">
                <button type="button" onClick={() => handleSort('index')} className="hover:text-slate-900">
                  Row {renderSortIcon('index')}
                </button>
              </th>
              {idColumn && <th className="py-2.5 px-3 whitespace-nowrap">{idColumn.replace(/_/g, ' ')}</th>}
              <th className="py-2.5 px-3 whitespace-nowrap">Classification</th>
              <th className="py-2.5 px-3 text-right whitespace-nowrap">
                <button
                  type="button"
                  onClick={() => handleSort('anomalyScore')}
                  className="hover:text-slate-900"
                >
                  Anomaly Score {renderSortIcon('anomalyScore')}
                </button>
              </th>
              <th className="py-2.5 px-3 text-right whitespace-nowrap">
                <button
                  type="button"
                  onClick={() => handleSort('avgPathLength')}
                  className="hover:text-slate-900"
                >
                  Avg Path Len {renderSortIcon('avgPathLength')}
                </button>
              </th>
              {visibleNumericCols.map((col) => (
                <th key={col} className="py-2.5 px-3 text-right whitespace-nowrap">
                  <button type="button" onClick={() => handleSort(col)} className="hover:text-slate-900">
                    {col.replace(/_/g, ' ')} {renderSortIcon(col)}
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 text-xs">
            {filteredPoints.length === 0 ? (
              <tr>
                <td
                  colSpan={5 + (idColumn ? 1 : 0) + visibleNumericCols.length}
                  className="py-10 text-center text-slate-500"
                >
                  No records match the current filter criteria.
                </td>
              </tr>
            ) : (
              filteredPoints.map((point) => {
                const isAnomaly = point.label === -1;
                const isSelected = selectedRowIndex === point.index;
                return (
                  <tr
                    key={point.index}
                    onClick={() => onSelectPoint(point)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-blue-50/70'
                        : isAnomaly
                          ? 'bg-red-50/25 hover:bg-red-50/55'
                          : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-2.5 pl-6 pr-3 font-mono tabular-nums text-slate-500">
                      #{point.index}
                    </td>
                    {idColumn && (
                      <td className="py-2.5 px-3 font-mono text-slate-800 whitespace-nowrap">
                        {String(point.values[idColumn] ?? '—')}
                      </td>
                    )}
                    <td className="py-2.5 px-3 whitespace-nowrap font-medium">
                      {isAnomaly ? (
                        <span className="text-red-600">▲ Anomaly (-1)</span>
                      ) : (
                        <span className="text-slate-600">● Normal (+1)</span>
                      )}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-mono tabular-nums font-medium ${
                        isAnomaly ? 'text-red-700' : 'text-slate-900'
                      }`}
                    >
                      {point.anomalyScore.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                      {point.avgPathLength.toFixed(2)}
                    </td>
                    {visibleNumericCols.map((col) => (
                      <td key={col} className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {point.numericValues[col] !== undefined ? point.numericValues[col].toFixed(2) : '—'}
                      </td>
                    ))}
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
