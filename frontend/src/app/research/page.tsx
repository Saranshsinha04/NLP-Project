"use client";

import React, { useEffect, useState } from "react";
import { AlertCircle, BarChart3, CheckCircle2, Info, Loader2 } from "lucide-react";
import { ClinicalBarChart, type ChartSeries } from "@/components/ClinicalBarChart";
import { VerificationStatusBadge } from "@/components/StatusBadges";
import { fetchResearchMetrics } from "@/lib/api";
import type { ResearchMetricsResponse } from "@/types/api";

type EvalSplitKey = "test" | "researcher_audited_50";

const MODEL_ORDER: Array<{ key: string; label: string; color: string }> = [
  { key: "zero_shot_flan_t5", label: "Zero-Shot", color: "#94A3B8" },
  { key: "baseline_ft_flan_t5", label: "Baseline FT", color: "#2563EB" },
  {
    key: "ablation_findings_only_flan_t5",
    label: "Findings-Only Ablation",
    color: "#0EA5E9",
  },
  {
    key: "proposed_claim_guided_flan_t5",
    label: "Claim-Guided (Proposed)",
    color: "#0D9488",
  },
];

const MODEL_SERIES: ChartSeries[] = MODEL_ORDER.map(({ key, label, color }) => ({
  key,
  label,
  color,
}));

export default function ResearchDashboardPage() {
  const [data, setData] = useState<ResearchMetricsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [splitKey, setSplitKey] = useState<EvalSplitKey>("test");
  const [selectedExampleIdx, setSelectedExampleIdx] = useState<number>(0);

  useEffect(() => {
    let active = true;
    fetchResearchMetrics()
      .then((res) => {
        if (active) {
          setData(res);
          setError(null);
        }
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white p-12 text-sm text-slate-600 shadow-sm">
        <Loader2 className="h-5 w-5 animate-spin text-teal-600" />
        <span>Loading live experimental metrics from FastAPI...</span>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="flex items-start gap-3 rounded-lg border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" />
        <div>
          <div className="font-semibold">
            Could not load Phase 4 evaluation metrics
          </div>
          <p className="mt-1">{error ?? "Unknown API error."}</p>
        </div>
      </div>
    );
  }

  const splitLabel =
    splitKey === "test"
      ? "Held-Out Test Split (n = 313)"
      : "Researcher-Audited Eval Set (n = 50)";

  const getBlock = (modelKey: string) => data.results[modelKey]?.[splitKey];
  const stress = data.stage_c_stress_test_summary;
  const ds = data.dataset_statistics;
  const activeExample =
    data.error_analysis_examples[selectedExampleIdx] ?? null;

  return (
    <div className="space-y-6">
      {/* Header & Split Switcher */}
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-teal-700">
              <BarChart3 className="h-4 w-4" />
              <span>Actual Experimental Artifacts (Zero Hardcoded Numbers)</span>
            </div>
            <h1 className="mt-1 text-2xl font-semibold tracking-tight text-slate-900">
              ClaimPreserve Research Dashboard
            </h1>
            <p className="mt-1 text-sm text-slate-600">
              Controlled comparison across Zero-Shot, Conventional Fine-Tuning,
              Findings-Only Ablation, and Claim-Guided FLAN-T5-Small evaluated with
              independent Stage C NLI verification ({data.verifier_model}).
            </p>
          </div>

          <div className="inline-flex shrink-0 rounded-md border border-slate-200 bg-slate-100 p-1">
            {(
              [
                ["test", "Test Split (n=313)"],
                ["researcher_audited_50", "Audited Eval (n=50)"],
              ] as Array<[EvalSplitKey, string]>
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setSplitKey(k)}
                className={`rounded px-3 py-1.5 text-xs font-semibold transition-colors ${
                  splitKey === k
                    ? "bg-white text-blue-700 shadow-sm"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {/* High-level verified corpus & stress test KPIs */}
        <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
            <div className="text-xs text-slate-500">
              OpenI Patient-Level Splits
            </div>
            <div className="mt-1 text-lg font-semibold text-slate-900 tabular-nums">
              {ds
                ? `${ds.leakage_verification.counts.train} / ${ds.leakage_verification.counts.val} / ${ds.leakage_verification.counts.test}`
                : "N/A"}
            </div>
            <div className="mt-0.5 flex items-center gap-1 text-xs text-teal-700">
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>
                {ds?.leakage_verification.leakage_free
                  ? "Zero patient/cluster leakage"
                  : "Leakage check"}
              </span>
            </div>
          </div>

          <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
            <div className="text-xs text-slate-500">
              Stage C Stress Test (250 Cases)
            </div>
            <div className="mt-1 text-lg font-semibold text-slate-900 tabular-nums">
              {stress
                ? `F1 ${stress.overall_stage_c.f1.toFixed(3)} • Prec ${stress.overall_stage_c.precision.toFixed(3)}`
                : "N/A"}
            </div>
            <div className="mt-0.5 text-xs text-slate-600">
              Faithful specificity:{" "}
              <strong>
                {stress
                  ? `${(stress.overall_stage_c.specificity_on_faithful * 100).toFixed(0)}%`
                  : "N/A"}
              </strong>{" "}
              vs Sim&lt;0.60:{" "}
              {stress
                ? `${(stress.overall_similarity_lt_060.specificity_on_faithful * 100).toFixed(0)}%`
                : "N/A"}
            </div>
          </div>

          <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
            <div className="text-xs text-slate-500">
              Claim-Guided vs Baseline FT ({splitKey === "test" ? "Test" : "Audited"})
            </div>
            <div className="mt-1 text-lg font-semibold text-slate-900 tabular-nums">
              Pol {(getBlock("proposed_claim_guided_flan_t5").clinical_preservation.polarity_preservation_rate * 100).toFixed(1)}% vs{" "}
              {(getBlock("baseline_ft_flan_t5").clinical_preservation.polarity_preservation_rate * 100).toFixed(1)}%
            </div>
            <div className="mt-0.5 text-xs text-slate-600 tabular-nums">
              Unc Pres: {(getBlock("proposed_claim_guided_flan_t5").clinical_preservation.uncertainty_preservation_matched * 100).toFixed(1)}% vs{" "}
              {(getBlock("baseline_ft_flan_t5").clinical_preservation.uncertainty_preservation_matched * 100).toFixed(1)}%
            </div>
          </div>

          <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
            <div className="text-xs text-slate-500">
              Proposed Full Pipeline Latency ({splitKey === "test" ? "Test" : "Cached 50"})
            </div>
            <div className="mt-1 text-lg font-semibold text-slate-900 tabular-nums">
              {getBlock("proposed_claim_guided_flan_t5").efficiency.total_pipeline_mean_latency_ms.toFixed(1)} ms
            </div>
            <div className="mt-0.5 text-xs text-slate-600 tabular-nums">
              Gen {getBlock("proposed_claim_guided_flan_t5").efficiency.gen_mean_latency_ms.toFixed(1)} + Stage C{" "}
              {getBlock("proposed_claim_guided_flan_t5").efficiency.stage_c_verify_mean_latency_ms.toFixed(1)} ms
            </div>
          </div>
        </div>
      </div>

      {/* RadGraph compatibility notice */}
      {!data.radgraph_upstream_available && (
        <div className="flex items-start gap-2.5 rounded-lg border border-blue-200 bg-blue-50/70 px-4 py-3 text-xs text-blue-900">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-700" />
          <div>
            <strong>Metric Transparency Note:</strong> Upstream{" "}
            <code>radgraph==0.1.18</code> failed runtime initialization under{" "}
            <code>transformers==5.24.0</code> (
            <code>{data.radgraph_upstream_error}</code>). ClaimPreserve reports
            deterministic <strong>RadGraph-Schema F1</strong> over{" "}
            <code>(canonical_finding, location, OBS-DP / OBS-DA / OBS-U)</code>{" "}
            triples instead.
          </div>
        </div>
      )}

      {/* Charts Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <ClinicalBarChart
          title={`Clinical Preservation — ${splitLabel}`}
          subtitle="Higher is better (0.00–1.00, Stage C audited)"
          series={MODEL_SERIES}
          yMax={1.05}
          groups={[
            {
              label: "Claim Coverage",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).clinical_preservation.claim_coverage,
              ),
            },
            {
              label: "Polarity Pres.",
              values: MODEL_ORDER.map(
                (m) =>
                  getBlock(m.key).clinical_preservation
                    .polarity_preservation_rate,
              ),
            },
            {
              label: "Uncertainty Pres.",
              values: MODEL_ORDER.map(
                (m) =>
                  getBlock(m.key).clinical_preservation
                    .uncertainty_preservation_matched,
              ),
            },
            {
              label: "RG-Schema F1",
              values: MODEL_ORDER.map(
                (m) =>
                  getBlock(m.key).clinical_preservation
                    .radgraph_schema_f1_vs_source,
              ),
            },
          ]}
        />

        <ClinicalBarChart
          title={`Reliability Failure Rates — ${splitLabel}`}
          subtitle="Lower is better (0.00–0.40 scale)"
          series={MODEL_SERIES}
          yMax={0.4}
          valueFormatter={(v) => v.toFixed(3)}
          groups={[
            {
              label: "Omission Rate",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).reliability.omission_rate,
              ),
            },
            {
              label: "Contradiction Rate",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).reliability.contradiction_rate,
              ),
            },
            {
              label: "Certainty Shift",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).reliability.certainty_shift_rate,
              ),
            },
            {
              label: "Unsupported Rate",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).reliability.unsupported_claim_rate,
              ),
            },
          ]}
        />

        <ClinicalBarChart
          title={`Text Quality (ROUGE & BERTScore) — ${splitLabel}`}
          subtitle="Semantic and lexical similarity vs. split reference summaries"
          series={MODEL_SERIES}
          yMax={1.05}
          groups={[
            {
              label: "ROUGE-1",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).text_quality.rouge1,
              ),
            },
            {
              label: "ROUGE-2",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).text_quality.rouge2,
              ),
            },
            {
              label: "ROUGE-L",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).text_quality.rougeL,
              ),
            },
            {
              label: "BERTScore F1",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).text_quality.bertscore_f1,
              ),
            },
          ]}
        />

        <ClinicalBarChart
          title={`Model & Verification Mean Latency (ms) — ${splitLabel}`}
          subtitle="NVIDIA GTX 1650 CUDA latency in milliseconds"
          series={MODEL_SERIES}
          yMax={1250}
          valueFormatter={(v) => v.toFixed(0)}
          groups={[
            {
              label: "Stage B Generation",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).efficiency.gen_mean_latency_ms,
              ),
            },
            {
              label: "Stage C Verify",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).efficiency.stage_c_verify_mean_latency_ms,
              ),
            },
            {
              label: "Total Pipeline",
              values: MODEL_ORDER.map(
                (m) => getBlock(m.key).efficiency.total_pipeline_mean_latency_ms,
              ),
            },
          ]}
        />
      </div>

      {/* Stage C Perturbation Stress Test Chart */}
      {stress && (
        <ClinicalBarChart
          title="Stage C Verifier vs. Surface Similarity on 250 Perturbation Cases"
          subtitle="Faithful should stay LOW (false positive rate); perturbations should stay HIGH (error catch rate)"
          yMax={1.1}
          series={[
            {
              key: "stage_c",
              label: "Stage C Verifier (Claim + DeBERTa NLI)",
              color: "#0D9488",
            },
            {
              key: "sim_060",
              label: "Surface Similarity (< 0.60)",
              color: "#94A3B8",
            },
            {
              key: "sim_025",
              label: "Surface Similarity (< 0.25)",
              color: "#64748B",
            },
          ]}
          groups={[
            {
              label: "Faithful (FP ↓)",
              values: [
                stress.per_condition.faithful.stage_c_flag_rate,
                stress.per_condition.faithful.sim_060_flag_rate,
                stress.per_condition.faithful.sim_025_flag_rate,
              ],
            },
            {
              label: "Polarity Flip (↑)",
              values: [
                stress.per_condition.polarity_flip.stage_c_flag_rate,
                stress.per_condition.polarity_flip.sim_060_flag_rate,
                stress.per_condition.polarity_flip.sim_025_flag_rate,
              ],
            },
            {
              label: "Certainty Esc. (↑)",
              values: [
                stress.per_condition.certainty_escalation.stage_c_flag_rate,
                stress.per_condition.certainty_escalation.sim_060_flag_rate,
                stress.per_condition.certainty_escalation.sim_025_flag_rate,
              ],
            },
            {
              label: "Omission (↑)",
              values: [
                stress.per_condition.omission.stage_c_flag_rate,
                stress.per_condition.omission.sim_060_flag_rate,
                stress.per_condition.omission.sim_025_flag_rate,
              ],
            },
            {
              label: "Unsupported (↑)",
              values: [
                stress.per_condition.unsupported_hallucination.stage_c_flag_rate,
                stress.per_condition.unsupported_hallucination.sim_060_flag_rate,
                stress.per_condition.unsupported_hallucination.sim_025_flag_rate,
              ],
            },
          ]}
        />
      )}

      {/* Full Quantitative Table */}
      <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="text-base font-semibold text-slate-900">
          Complete Quantitative Results — {splitLabel}
        </h2>
        <div className="mt-4 overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs tabular-nums">
            <thead>
              <tr className="bg-slate-50 font-semibold uppercase tracking-wide text-slate-600">
                <th className="px-3 py-2.5">Model</th>
                <th className="px-2.5 py-2.5">ROUGE-L</th>
                <th className="px-2.5 py-2.5">BERTScore</th>
                <th className="px-2.5 py-2.5">RG-Schema F1</th>
                <th className="px-2.5 py-2.5">Coverage</th>
                <th className="px-2.5 py-2.5">Pol. Pres</th>
                <th className="px-2.5 py-2.5">Unc. Pres</th>
                <th className="px-2.5 py-2.5">Contradict</th>
                <th className="px-2.5 py-2.5">Unsup.</th>
                <th className="px-2.5 py-2.5">FRE Out</th>
                <th className="px-2.5 py-2.5">Clean Pass</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {MODEL_ORDER.map((m) => {
                const b = getBlock(m.key);
                return (
                  <tr key={m.key} className="hover:bg-slate-50">
                    <td className="px-3 py-2.5 font-semibold text-slate-900">
                      {m.label}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.text_quality.rougeL.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.text_quality.bertscore_f1.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.clinical_preservation.radgraph_schema_f1_vs_source.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.clinical_preservation.claim_coverage.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.clinical_preservation.polarity_preservation_rate.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.clinical_preservation.uncertainty_preservation_matched.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.reliability.contradiction_rate.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.reliability.unsupported_claim_rate.toFixed(4)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {b.readability.avg_fre_output.toFixed(2)}
                    </td>
                    <td className="px-2.5 py-2.5">
                      {(b.reliability.cleanly_verified_reports_rate * 100).toFixed(1)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Qualitative Error Analysis Browser */}
      {data.error_analysis_examples.length > 0 && activeExample && (
        <div className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-col gap-3 border-b border-slate-100 pb-4 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Real Qualitative Error Analysis (Researcher-Audited Subset)
              </h2>
              <p className="text-xs text-slate-500">
                Inspect actual Stage B errors intercepted by Stage C NLI
                verification (no fabricated illustrations).
              </p>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {data.error_analysis_examples.map((ex, idx) => (
                <button
                  key={`${ex.category}-${ex.report_id}`}
                  type="button"
                  onClick={() => setSelectedExampleIdx(idx)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                    idx === selectedExampleIdx
                      ? "bg-teal-600 text-white"
                      : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  #{ex.report_id} ({ex.category.replace(/_/g, " ")})
                </button>
              ))}
            </div>
          </div>

          <div className="mt-4 space-y-3">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="rounded bg-slate-100 px-2 py-0.5 font-semibold text-slate-800">
                Model: {activeExample.model}
              </span>
              {activeExample.eval_stratum && (
                <span className="rounded bg-blue-50 px-2 py-0.5 font-medium text-blue-800">
                  Stratum: {activeExample.eval_stratum}
                </span>
              )}
              <span
                className={`rounded px-2 py-0.5 font-semibold ${
                  activeExample.needs_human_review
                    ? "bg-amber-100 text-amber-900"
                    : "bg-teal-100 text-teal-900"
                }`}
              >
                {activeExample.needs_human_review
                  ? `Flagged: ${activeExample.review_reasons.join(", ")}`
                  : "Cleanly Verified"}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
                <div className="text-xs font-semibold text-slate-600">
                  Original Report
                </div>
                <p className="mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-slate-800">
                  {activeExample.source_report}
                </p>
              </div>
              <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
                <div className="text-xs font-semibold text-slate-600">
                  Model Predicted Output
                </div>
                <p className="mt-1.5 whitespace-pre-wrap text-xs leading-relaxed text-slate-800">
                  {activeExample.predicted_text}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap gap-2">
              {activeExample.verified_claims.map((vc) => (
                <div
                  key={vc.source_claim.claim_id}
                  className="inline-flex items-center gap-1.5 rounded border border-slate-200 bg-white px-2.5 py-1 text-xs"
                >
                  <VerificationStatusBadge status={vc.status} />
                  <span className="font-medium text-slate-800">
                    {vc.source_claim.canonical_finding}
                  </span>
                </div>
              ))}
              {activeExample.unsupported_claims.map((uc, i) => (
                <div
                  key={`u-${i}`}
                  className="inline-flex items-center gap-1.5 rounded border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs"
                >
                  <VerificationStatusBadge status={uc.status} />
                  <span className="font-medium text-slate-800">
                    {uc.simplified_claim.canonical_finding}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
