"use client";

import React, { useState } from "react";

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
}

export interface ChartGroup {
  label: string;
  values: number[];
}

interface ClinicalBarChartProps {
  title: string;
  subtitle?: string;
  series: ChartSeries[];
  groups: ChartGroup[];
  yMax?: number;
  yMin?: number;
  valueFormatter?: (v: number) => string;
}

export function ClinicalBarChart({
  title,
  subtitle,
  series,
  groups,
  yMax = 1.0,
  yMin = 0.0,
  valueFormatter = (v: number) => v.toFixed(2),
}: ClinicalBarChartProps) {
  const [hovered, setHovered] = useState<{
    groupLabel: string;
    seriesLabel: string;
    value: number;
  } | null>(null);

  const width = 760;
  const height = 290;
  const padLeft = 52;
  const padRight = 20;
  const padTop = 22;
  const padBottom = 46;

  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const range = Math.max(1e-6, yMax - yMin);
  const zeroY = padTop + ((yMax - 0) / range) * plotH;

  const ticks = 5;
  const gridTicks = Array.from({ length: ticks + 1 }, (_, i) => {
    const val = yMin + (i / ticks) * range;
    const y = padTop + ((yMax - val) / range) * plotH;
    return { val, y };
  });

  const groupSlotW = plotW / Math.max(1, groups.length);
  const innerGroupW = groupSlotW * 0.72;
  const barGap = 4;
  const barW = Math.max(
    10,
    (innerGroupW - barGap * (series.length - 1)) / Math.max(1, series.length),
  );

  return (
    <div className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm">
      <div className="mb-3 flex flex-col gap-1 sm:flex-row sm:items-baseline sm:justify-between">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
          {subtitle && <p className="text-xs text-slate-500">{subtitle}</p>}
        </div>
        {hovered ? (
          <div className="text-xs font-medium text-blue-700 tabular-nums">
            {hovered.groupLabel} — {hovered.seriesLabel}:{" "}
            {valueFormatter(hovered.value)}
          </div>
        ) : (
          <div className="text-xs text-slate-400">Hover bars for exact figures</div>
        )}
      </div>

      <div className="w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full min-w-[540px]"
          role="img"
          aria-label={title}
        >
          <rect
            x={padLeft}
            y={padTop}
            width={plotW}
            height={plotH}
            fill="#F8FAFC"
            rx={4}
          />

          {gridTicks.map((t, idx) => (
            <g key={idx}>
              <line
                x1={padLeft}
                y1={t.y}
                x2={width - padRight}
                y2={t.y}
                stroke={Math.abs(t.val) < 1e-6 ? "#94A3B8" : "#E2E8F0"}
                strokeDasharray={Math.abs(t.val) < 1e-6 ? undefined : "3 3"}
              />
              <text
                x={padLeft - 8}
                y={t.y + 4}
                textAnchor="end"
                fontSize="11"
                fill="#64748B"
              >
                {valueFormatter(t.val)}
              </text>
            </g>
          ))}

          {groups.map((grp, gIdx) => {
            const totalBarsW =
              series.length * barW + (series.length - 1) * barGap;
            const groupStartX =
              padLeft + gIdx * groupSlotW + (groupSlotW - totalBarsW) / 2;

            return (
              <g key={grp.label}>
                {series.map((s, sIdx) => {
                  const val = grp.values[sIdx] ?? 0;
                  const clampedVal = Math.max(yMin, Math.min(yMax, val));
                  const valY = padTop + ((yMax - clampedVal) / range) * plotH;
                  const clampedZero = Math.max(
                    padTop,
                    Math.min(padTop + plotH, zeroY),
                  );
                  const rectY = val >= 0 ? valY : clampedZero;
                  const rectH = Math.max(2, Math.abs(valY - clampedZero));
                  const bx = groupStartX + sIdx * (barW + barGap);

                  return (
                    <g
                      key={s.key}
                      onMouseEnter={() =>
                        setHovered({
                          groupLabel: grp.label,
                          seriesLabel: s.label,
                          value: val,
                        })
                      }
                      onMouseLeave={() => setHovered(null)}
                      className="cursor-pointer"
                    >
                      <rect
                        x={bx}
                        y={rectY}
                        width={barW}
                        height={rectH}
                        rx={3}
                        fill={s.color}
                      />
                      <text
                        x={bx + barW / 2}
                        y={val >= 0 ? rectY - 5 : rectY + rectH + 11}
                        textAnchor="middle"
                        fontSize="10"
                        fontWeight="600"
                        fill="#334155"
                      >
                        {valueFormatter(val)}
                      </text>
                    </g>
                  );
                })}
                <text
                  x={padLeft + gIdx * groupSlotW + groupSlotW / 2}
                  y={height - 16}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontWeight="500"
                  fill="#0F172A"
                >
                  {grp.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-4 border-t border-slate-100 pt-3">
        {series.map((s) => (
          <div key={s.key} className="flex items-center gap-2 text-xs text-slate-700">
            <span
              className="h-3 w-3 rounded-sm"
              style={{ backgroundColor: s.color }}
            />
            <span>{s.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
