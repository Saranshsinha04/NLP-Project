"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  Columns2,
  FileText,
  Menu,
  ShieldCheck,
  X,
} from "lucide-react";
import { fetchHealth } from "@/lib/api";
import type { HealthResponse } from "@/types/api";

const NAV_ITEMS = [
  { href: "/", label: "Report Simplification", icon: FileText },
  { href: "/results", label: "Simplified Results", icon: ShieldCheck },
  { href: "/compare", label: "Original vs Simplified", icon: Columns2 },
  { href: "/research", label: "Research Dashboard", icon: BarChart3 },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState<boolean>(false);
  const [mobileOpen, setMobileOpen] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((data) => {
        if (active) {
          setHealth(data);
          setHealthErr(false);
        }
      })
      .catch(() => {
        if (active) setHealthErr(true);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50">
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <Link href="/" className="flex items-center gap-2.5">
              <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-teal-600 text-white shadow-sm">
                <Activity className="h-5 w-5" />
              </span>
              <div>
                <div className="text-base font-semibold tracking-tight text-slate-900">
                  ClaimPreserve
                </div>
                <div className="text-xs text-slate-500">
                  Explainable Radiology Simplification
                </div>
              </div>
            </Link>
          </div>

          <nav
            aria-label="Primary"
            className="hidden items-center gap-1 md:flex"
          >
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = pathname === href;
              return (
                <Link
                  key={href}
                  href={href}
                  className={`flex items-center gap-1.5 rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                    active
                      ? "bg-blue-50 text-blue-700"
                      : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            <div
              className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium sm:inline-flex ${
                healthErr
                  ? "border-rose-200 bg-rose-50 text-rose-700"
                  : health?.status === "ok"
                    ? "border-teal-200 bg-teal-50 text-teal-800"
                    : "border-slate-200 bg-slate-100 text-slate-600"
              }`}
              title={
                health
                  ? `Device: ${health.device} | NLI: ${health.nli_model}`
                  : "Checking FastAPI backend readiness"
              }
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  healthErr
                    ? "bg-rose-500"
                    : health?.status === "ok"
                      ? "bg-teal-600"
                      : "bg-slate-400"
                }`}
              />
              <span>
                {healthErr
                  ? "API Offline"
                  : health
                    ? `API Ready (${health.cuda_available ? "CUDA" : health.device.toUpperCase()})`
                    : "Connecting..."}
              </span>
            </div>

            <button
              type="button"
              aria-label="Toggle navigation menu"
              onClick={() => setMobileOpen((prev) => !prev)}
              className="inline-flex items-center justify-center rounded-md border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 md:hidden"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {mobileOpen && (
          <div className="border-t border-slate-200 bg-white px-4 py-2 md:hidden">
            <div className="flex flex-col gap-1">
              {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
                const active = pathname === href;
                return (
                  <Link
                    key={href}
                    href={href}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center gap-2 rounded-md px-3 py-2 text-sm font-medium ${
                      active
                        ? "bg-blue-50 text-blue-700"
                        : "text-slate-600 hover:bg-slate-100"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{label}</span>
                  </Link>
                );
              })}
            </div>
          </div>
        )}
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
        {children}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-col gap-1 px-4 py-4 text-xs text-slate-600 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
          <p>
            <span className="font-semibold text-slate-800">
              Research Notice:
            </span>{" "}
            ClaimPreserve is an experimental NLP research system (Stage A Claims
            + Stage B FLAN-T5 + Stage C DeBERTa NLI). Not a medical device or
            diagnostic guarantee.
          </p>
          <p className="text-slate-500">
            Always verify flagged or clinical statements with a licensed clinician.
          </p>
        </div>
      </footer>
    </div>
  );
}
