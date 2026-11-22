import type { Metadata } from "next";
import "./globals.css";
import { ReportProvider } from "@/context/ReportContext";
import { AppShell } from "@/components/AppShell";

export const metadata: Metadata = {
  title: "ClaimPreserve — Explainable Radiology Report Simplification",
  description:
    "Clinical NLP research workbench investigating claim-guided fine-tuning and independent NLI claim verification for radiology reports.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900">
        <ReportProvider>
          <AppShell>{children}</AppShell>
        </ReportProvider>
      </body>
    </html>
  );
}
