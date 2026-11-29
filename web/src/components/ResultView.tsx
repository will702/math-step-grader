"use client";

import { useState } from "react";
import {
  type GradeResult,
  type LineStatus,
  regrade,
  saveSample,
} from "@/lib/api";
import Latex from "./Latex";

const STATUS: Record<LineStatus, { label: string; color: string; badge: string }> = {
  given: { label: "Diketahui", color: "#16a34a", badge: "bg-green-100 text-green-900" },
  ok: { label: "Benar", color: "#16a34a", badge: "bg-green-100 text-green-900" },
  error: { label: "Salah", color: "#dc2626", badge: "bg-red-100 text-red-900" },
  ok_after_error: {
    label: "Benar (setelah kesalahan)",
    color: "#6b7280",
    badge: "bg-slate-200 text-slate-800",
  },
  unparseable: { label: "Tidak terbaca", color: "#d97706", badge: "bg-amber-100 text-amber-900" },
};

interface Props {
  result: GradeResult;
  imageUrl: string | null;
  onResult: (r: GradeResult) => void;
  onError: (msg: string) => void;
  sampleCount: number | null;
  onSampleCount: (n: number) => void;
}

export default function ResultView({
  result,
  imageUrl,
  onResult,
  onError,
  sampleCount,
  onSampleCount,
}: Props) {
  const [edits, setEdits] = useState<string[]>(() => result.lines.map((l) => l.latex));
  const [selected, setSelected] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [truth, setTruth] = useState<string>("");
  const [notes, setNotes] = useState("");
  const [saved, setSaved] = useState(false);

  const size = result.image_size;
  const dirty = result.lines.some((l, i) => edits[i] !== l.latex);

  async function doRegrade() {
    // Empty lines are sent as-is (never dropped) so line indices stay aligned with the boxes.
    const lines = result.lines.map((l, i) => (edits[i] ?? l.latex).trim());
    if (lines.length > 50 || lines.some((l) => l.length > 500)) {
      onError("Maksimal 50 baris dan 500 karakter per baris.");
      return;
    }
    if (!lines.some(Boolean)) {
      onError("Isi minimal satu baris LaTeX.");
      return;
    }
    setBusy(true);
    try {
      const r = await regrade(lines, result.image_id);
      onResult({ ...r, image_id: result.image_id ?? r.image_id });
    } catch (e) {
      onError(e instanceof Error ? e.message : "Gagal memeriksa ulang.");
    } finally {
      setBusy(false);
    }
  }

  async function doSave() {
    if (!result.image_id) return;
    setBusy(true);
    try {
      const res = await saveSample({
        image_id: result.image_id,
        lines: result.lines.map((l, i) => ({ bbox: l.bbox, latex: edits[i] ?? l.latex })),
        first_error_line: truth === "" ? null : Number(truth),
        notes,
      });
      onSampleCount(res.count);
      setSaved(true);
    } catch (e) {
      onError(e instanceof Error ? e.message : "Gagal menyimpan data uji.");
    } finally {
      setBusy(false);
    }
  }

  function select(i: number) {
    setSelected(i);
    document.getElementById(`line-${i}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // Indeks baris dari pipeline bisa 0- atau 1-based; tampilkan selalu 1-based.
  const base = result.lines[0]?.index ?? 0;
  const fe = result.first_error_line;
  const allUnparse = result.lines.length > 0 && result.lines.every((l) => l.status === "unparseable");

  return (
    <div className="space-y-5">
      <div
        role="status"
        className={`rounded-lg border p-4 text-base font-semibold ${
          fe !== null
            ? "border-red-300 bg-red-50 text-red-900"
            : allUnparse
              ? "border-amber-300 bg-amber-50 text-amber-900"
              : "border-green-300 bg-green-50 text-green-900"
        }`}
      >
        {fe !== null
          ? `Kesalahan pertama di baris ${fe - base + 1}`
          : allUnparse
            ? "Baris tidak dapat dibaca. Periksa atau perbaiki LaTeX di bawah."
            : "Semua langkah benar"}
        {result.timing_ms !== undefined && (
          <span className="ml-2 text-sm font-normal text-slate-600">
            ({Math.round(result.timing_ms)} ms)
          </span>
        )}
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        {imageUrl && size && (
          <div className="min-w-0">
            <div className="relative w-full overflow-hidden rounded-lg border border-slate-300 bg-white">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={imageUrl} alt="Foto solusi" className="block h-auto w-full" />
              <svg
                viewBox={`0 0 ${size[0]} ${size[1]}`}
                className="absolute inset-0 h-full w-full"
                role="group"
                aria-label="Kotak baris"
              >
                {result.lines.map((l, i) => {
                  if (!l.bbox) return null;
                  const [x, y, w, h] = l.bbox;
                  const c = STATUS[l.status].color;
                  const on = selected === i;
                  return (
                    <rect
                      key={i}
                      x={x}
                      y={y}
                      width={w}
                      height={h}
                      fill={c}
                      fillOpacity={on ? 0.3 : 0.1}
                      stroke={c}
                      strokeWidth={on ? 5 : 3}
                      vectorEffect="non-scaling-stroke"
                      className="cursor-pointer"
                      tabIndex={0}
                      aria-label={`Baris ${i + 1}: ${STATUS[l.status].label}`}
                      onClick={() => select(i)}
                      onKeyDown={(e) => e.key === "Enter" && select(i)}
                    />
                  );
                })}
              </svg>
            </div>
            <p className="mt-2 text-sm text-slate-600">
              Hijau = benar, merah = salah, kuning = tidak terbaca, abu-abu = setelah kesalahan.
            </p>
          </div>
        )}

        <ol className="min-w-0 space-y-3">
          {result.lines.map((l, i) => {
            const st = STATUS[l.status];
            const conf = l.confidence;
            return (
              <li
                key={i}
                id={`line-${i}`}
                className={`rounded-lg border bg-white p-3 ${
                  l.status === "error" ? "border-red-400" : "border-slate-300"
                } ${selected === i ? "ring-2 ring-blue-500" : ""}`}
                onClick={() => setSelected(i)}
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-sm font-bold text-slate-700">#{i + 1}</span>
                  <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${st.badge}`}>
                    {st.label}
                  </span>
                  {conf !== null && (
                    <span className="flex items-center gap-1 text-xs text-slate-700">
                      <span
                        className="h-2 w-16 overflow-hidden rounded bg-slate-200"
                        role="progressbar"
                        aria-label="Keyakinan OCR"
                        aria-valuenow={Math.round(conf * 100)}
                        aria-valuemin={0}
                        aria-valuemax={100}
                      >
                        <span
                          className="block h-full bg-blue-600"
                          style={{ width: `${Math.round(conf * 100)}%` }}
                        />
                      </span>
                      {Math.round(conf * 100)}%
                    </span>
                  )}
                </div>
                <div className="mt-2 overflow-x-auto py-1 text-lg">
                  <Latex tex={edits[i] ?? l.latex} />
                </div>
                {l.message && <p className="mt-1 text-sm text-slate-800">{l.message}</p>}
                {l.status === "error" && l.correction && (
                  <div className="mt-2 rounded-md border-2 border-red-500 bg-red-50 p-2">
                    <div className="text-xs font-bold uppercase text-red-800">Koreksi</div>
                    <div className="overflow-x-auto text-lg">
                      <Latex tex={l.correction} />
                    </div>
                  </div>
                )}
                <label className="mt-2 block text-xs font-medium text-slate-700">
                  LaTeX baris {i + 1}
                  <input
                    type="text"
                    value={edits[i] ?? ""}
                    onChange={(e) =>
                      setEdits((prev) => prev.map((v, j) => (j === i ? e.target.value : v)))
                    }
                    className="mt-1 block w-full rounded border border-slate-400 bg-white px-2 py-1 font-mono text-sm text-slate-900"
                  />
                </label>
              </li>
            );
          })}
        </ol>
      </div>

      <button
        type="button"
        onClick={doRegrade}
        disabled={busy || !dirty}
        className="rounded-lg bg-blue-700 px-4 py-2 font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:bg-slate-400"
      >
        {busy ? "Memproses..." : "Periksa ulang"}
      </button>

      {result.image_id && (
        <section className="rounded-lg border border-slate-300 bg-white p-4">
          <h3 className="font-semibold">Simpan sebagai data uji</h3>
          <p className="text-sm text-slate-600">
            Jumlah sampel tersimpan: {sampleCount ?? "-"}
          </p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <label className="text-sm font-medium">
              Baris salah pertama (sebenarnya)
              <select
                value={truth}
                onChange={(e) => setTruth(e.target.value)}
                className="mt-1 block w-full rounded border border-slate-400 bg-white px-2 py-1.5"
              >
                <option value="">Tidak ada kesalahan</option>
                {result.lines.map((_, i) => (
                  <option key={i} value={base + i}>
                    Baris {i + 1}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-sm font-medium">
              Catatan
              <input
                type="text"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                className="mt-1 block w-full rounded border border-slate-400 bg-white px-2 py-1.5"
              />
            </label>
          </div>
          <button
            type="button"
            onClick={doSave}
            disabled={busy}
            className="mt-3 rounded-lg bg-slate-800 px-4 py-2 font-semibold text-white hover:bg-slate-900 disabled:bg-slate-400"
          >
            Simpan sebagai data uji
          </button>
          {saved && (
            <span role="status" className="ml-3 text-sm font-medium text-green-800">
              Tersimpan.
            </span>
          )}
        </section>
      )}
    </div>
  );
}
