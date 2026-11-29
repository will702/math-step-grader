"use client";

import katex from "katex";
import { useMemo } from "react";

export default function Latex({ tex, className }: { tex: string; className?: string }) {
  const html = useMemo(() => {
    if (!tex.trim()) return "";
    try {
      return katex.renderToString(tex, { throwOnError: false, displayMode: false });
    } catch {
      return "";
    }
  }, [tex]);
  if (!html) return <span className="text-slate-500 italic">(kosong)</span>;
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}
