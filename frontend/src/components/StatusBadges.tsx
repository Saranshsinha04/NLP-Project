"use client";

import React from "react";
import type { Certainty, Polarity, VerificationStatus } from "@/types/api";

export function PolarityBadge({ polarity }: { polarity: Polarity }) {
  const isPos = polarity === "positive";
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium ${
        isPos
          ? "border-blue-200 bg-blue-50 text-blue-800"
          : "border-slate-200 bg-slate-100 text-slate-700"
      }`}
    >
      {isPos ? "Positive" : "Negative / Absent"}
    </span>
  );
}

export function CertaintyBadge({ certainty }: { certainty: Certainty }) {
  const styles: Record<Certainty, string> = {
    definite: "border-slate-200 bg-white text-slate-700",
    possible: "border-amber-200 bg-amber-50 text-amber-800",
    uncertain: "border-orange-200 bg-orange-50 text-orange-800",
  };
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium capitalize ${styles[certainty]}`}
    >
      {certainty}
    </span>
  );
}

const STATUS_CONFIG: Record<
  VerificationStatus,
  { label: string; badgeClass: string }
> = {
  preserved: {
    label: "Preserved",
    badgeClass: "border-teal-200 bg-teal-50 text-teal-800",
  },
  missing: {
    label: "Missing / Omitted",
    badgeClass: "border-rose-200 bg-rose-50 text-rose-800",
  },
  polarity_changed: {
    label: "Polarity Changed",
    badgeClass: "border-rose-300 bg-rose-100 text-rose-900",
  },
  certainty_changed: {
    label: "Certainty Changed",
    badgeClass: "border-amber-200 bg-amber-50 text-amber-900",
  },
  unsupported: {
    label: "Unsupported Claim",
    badgeClass: "border-rose-300 bg-rose-50 text-rose-900",
  },
  inconclusive_human_review: {
    label: "Inconclusive — Human Review",
    badgeClass: "border-amber-300 bg-amber-50 text-amber-900",
  },
};

export function VerificationStatusBadge({
  status,
}: {
  status: VerificationStatus;
}) {
  const cfg = STATUS_CONFIG[status];
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${cfg.badgeClass}`}
    >
      {cfg.label}
    </span>
  );
}
