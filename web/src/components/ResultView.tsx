"use client";

import { useState, type ComponentType, type SVGProps } from "react";
import {
  type GradeResult,
  type LineStatus,
  regrade,
  saveSample,
} from "@/lib/api";
import Latex from "./Latex";
import { Check, Cross, Dash, Pencil, Question, Spinner } from "./Icons";

const STATUS: Record<
  LineStatus,
  { label: string; color: string; node: string; badge: string; Icon: ComponentType<SVGProps<SVGSVGElement>> }
> = {
  given: { label: "Diketahui", color: "#15803d", node: "bg-ok text-white", badge: "bg-ok-soft text-ok", Icon: Check },
  ok: { label: "Benar", color: "#15803d", node: "bg-ok text-white", badge: "bg-ok-soft text-ok", Icon: Check },
  error: { label: "Salah", color: "#c62828", node: "bg-err text-white", badge: "bg-err-soft text-err", Icon: Cross },
  ok_after_error: {
    label: "Benar (setelah kesalahan)",
    color: "#6b6a65",
    node: "bg-after-soft text-after ring-1 ring-after/40",
    badge: "bg-after-soft text-after",
    Icon: Dash,
  },
  unparseable: {
    label: "Tidak terbaca",
    color: "#b45309",
    node: "bg-warn text-white",
    badge: "bg-warn-soft text-warn",
    Icon: Question,
  },
};

const LEGEND: LineStatus[] = ["ok", "error", "unparseable", "ok_after_error"];
const LOW_CONF = 0.6;

interface Props {
  result: GradeResult;
  imageUrl: string | null;
  onResult: (r: GradeResult) => void;
  sampleCount: number | null;
  onSampleCount: (n: number) => void;
}

export default function ResultView({ result, imageUrl, onResult, sampleCount, onSampleCount }: Props) {
  const original = result.lines.map((l) => l.latex);
  const [edits, setEdits] = useState<string[]>(original);
  const [open, setOpen] = useState<boolean[]>(() =>
    result.lines.map((l) => l.status === "error" || l.status === "unparseable"),
  );
  const [selected, setSelected] = useState<number | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [truth, setTruth] = useState<string>("");
  const [notes, setNotes] = useState("");
  const [saved, setSaved] = useState(false);

  const size = result.image_size;
  const changed = result.lines.filter((l, i) => edits[i] !== l.latex).length;

  async function doRegrade() {
    // Empty lines are sent as-is (never dropped) so line indices stay aligned with the boxes.
    const lines = result.lines.map((l, i) => (edits[i] ?? l.latex).trim());
    if (lines.length > 50 || lines.some((l) => l.length > 500)) {
      setErr("Maksimal 50 baris dan 500 karakter per baris.");
      return;
    }
    if (!lines.some(Boolean)) {
      setErr("Isi minimal satu baris LaTeX.");
      return;
    }
    setBusy(true);
    setErr(null);
    try {
      const r = await regrade(lines, result.image_id);
      onResult({ ...r, image_id: result.image_id ?? r.image_id });
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Gagal memeriksa ulang.");
    } finally {
      setBusy(false);
    }
  }

  async function doSave() {
    if (!result.image_id) return;
    setBusy(true);
    setErr(null);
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
      setErr(e instanceof Error ? e.message : "Gagal menyimpan data uji.");
    } finally {
      setBusy(false);
    }
  }

  function select(i: number) {
    setSelected(i);
    document.getElementById(`line-${i}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  const setEdit = (i: number, v: string) => setEdits((prev) => prev.map((x, j) => (j === i ? v : x)));
  const toggle = (i: number) => setOpen((prev) => prev.map((x, j) => (j === i ? !x : x)));

  // Indeks baris dari pipeline bisa 0- atau 1-based; tampilkan selalu 1-based.
  const base = result.lines[0]?.index ?? 0;
  const fe = result.first_error_line;
  const feIdx = fe !== null ? fe - base : null;
  const allUnparse = result.lines.length > 0 && result.lines.every((l) => l.status === "unparseable");
  const nOk = result.lines.filter((l) => l.status === "ok" || l.status === "given").length;
  const nUnparse = result.lines.filter((l) => l.status === "unparseable").length;
  const active = hovered ?? selected;

  const tone =
    fe !== null
      ? { box: "border-err/30 bg-err-soft", icon: "bg-err text-white", Icon: Cross }
      : allUnparse
        ? { box: "border-warn/30 bg-warn-soft", icon: "bg-warn text-white", Icon: Question }
        : { box: "border-ok/30 bg-ok-soft", icon: "bg-ok text-white", Icon: Check };

  return (
    <div className="space-y-6">
      <div
        role="status"
        className={`animate-rise flex flex-wrap items-center gap-4 rounded-2xl border p-4 sm:p-5 ${tone.box}`}
      >
        <span className={`grid h-11 w-11 shrink-0 place-items-center rounded-full text-xl ${tone.icon}`}>
          <tone.Icon />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-lg font-bold">
            {feIdx !== null
              ? `Kesalahan pertama di baris ${feIdx + 1}`
              : allUnparse
                ? "Baris tidak dapat dibaca"
                : "Semua langkah benar"}
          </p>
          <p className="text-sm text-muted tabular-nums">
            {result.lines.length} baris · {nOk} benar
            {nUnparse > 0 && ` · ${nUnparse} tidak terbaca`}
            {result.timing_ms !== undefined && ` · ${Math.round(result.timing_ms)} ms`}
            {allUnparse && " · Perbaiki LaTeX di bawah lalu periksa ulang."}
          </p>
        </div>
        {feIdx !== null && (
          <button
            type="button"
            onClick={() => select(feIdx)}
            className="rounded-lg border border-err/40 bg-card px-3 py-1.5 text-sm font-semibold text-err hover:bg-err-soft"
          >
            Lihat baris salah
          </button>
        )}
      </div>

      <div className={`grid gap-6 ${imageUrl && size ? "lg:grid-cols-2" : ""}`}>
        {imageUrl && size && (
          <div className="min-w-0 lg:sticky lg:top-4 lg:self-start">
            <div className="relative w-full overflow-hidden rounded-xl border border-line bg-card shadow-sm">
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
                  const on = active === i;
                  return (
                    <rect
                      key={i}
                      x={x}
                      y={y}
                      width={w}
                      height={h}
                      rx={4}
                      fill={c}
                      fillOpacity={on ? 0.28 : 0.08}
                      stroke={c}
                      strokeWidth={on ? 4 : 2}
                      vectorEffect="non-scaling-stroke"
                      className="cursor-pointer transition-[fill-opacity] focus:outline-none"
                      tabIndex={0}
                      aria-label={`Baris ${i + 1}: ${STATUS[l.status].label}`}
                      onClick={() => select(i)}
                      onMouseEnter={() => setHovered(i)}
                      onMouseLeave={() => setHovered(null)}
                      onFocus={() => setHovered(i)}
                      onBlur={() => setHovered(null)}
                      onKeyDown={(e) => e.key === "Enter" && select(i)}
                    />
                  );
                })}
              </svg>
            </div>
            <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted" aria-label="Keterangan warna">
              {LEGEND.map((s) => (
                <li key={s} className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm" style={{ background: STATUS[s].color }} />
                  {STATUS[s].label}
                </li>
              ))}
            </ul>
          </div>
        )}

        <ol className="relative min-w-0 space-y-3" aria-label="Langkah-langkah">
          {result.lines.length > 1 && (
            <span aria-hidden="true" className="absolute top-6 bottom-6 left-[1.69rem] sm:left-[1.94rem] w-px bg-line-strong" />
          )}
          {result.lines.map((l, i) => {
            const st = STATUS[l.status];
            const conf = l.confidence;
            const low = conf !== null && conf < LOW_CONF;
            const isErr = l.status === "error";
            const alts = l.candidates.filter((c) => c.latex !== edits[i]).slice(0, 3);
            return (
              <li
                key={i}
                id={`line-${i}`}
                style={{ animationDelay: `${Math.min(i, 8) * 30}ms` }}
                className={`animate-rise relative flex gap-3 rounded-xl border p-3 transition-shadow sm:p-4 ${
                  isErr ? "border-err/40 border-l-4 border-l-err bg-err-soft/60" : "border-line bg-card"
                } ${active === i ? "ring-2 ring-accent/60" : ""}`}
                onClick={() => setSelected(i)}
                onMouseEnter={() => setHovered(i)}
                onMouseLeave={() => setHovered(null)}
              >
                <span
                  className={`relative z-10 grid h-7 w-7 shrink-0 place-items-center rounded-full text-sm ${st.node}`}
                  aria-hidden="true"
                >
                  <st.Icon />
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-muted tabular-nums">Baris {i + 1}</span>
                    <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${st.badge}`}>{st.label}</span>
                    {l.used_alternative && (
                      <span className="rounded-full bg-accent-soft px-2 py-0.5 text-xs font-semibold text-accent">
                        Bacaan alternatif
                      </span>
                    )}
                    {conf !== null && (
                      <span
                        className={`flex items-center gap-1.5 text-xs tabular-nums ${low ? "text-warn" : "text-muted"}`}
                      >
                        <span
                          className="h-1.5 w-14 overflow-hidden rounded-full bg-line"
                          role="progressbar"
                          aria-label="Keyakinan OCR"
                          aria-valuenow={Math.round(conf * 100)}
                          aria-valuemin={0}
                          aria-valuemax={100}
                        >
                          <span
                            className={`block h-full ${low ? "bg-warn" : "bg-accent"}`}
                            style={{ width: `${Math.round(conf * 100)}%` }}
                          />
                        </span>
                        {Math.round(conf * 100)}%{low && " · cek ulang"}
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        toggle(i);
                      }}
                      aria-expanded={open[i]}
                      aria-controls={`edit-${i}`}
                      className="ml-auto inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-semibold text-muted hover:bg-paper hover:text-ink"
                    >
                      <Pencil /> {open[i] ? "Tutup" : "Edit"}
                    </button>
                  </div>

                  <div className="mt-2 overflow-x-auto py-1 text-xl">
                    <Latex tex={edits[i] ?? l.latex} />
                  </div>
                  {l.message && <p className="mt-1 text-sm text-ink/80">{l.message}</p>}

                  {isErr && l.correction && (
                    <div className="mt-3 rounded-lg border border-ok/30 bg-card p-3">
                      <div className="text-xs font-bold uppercase tracking-wide text-ok">Seharusnya</div>
                      <div className="overflow-x-auto py-1 text-xl">
                        <Latex tex={l.correction} />
                      </div>
                    </div>
                  )}

                  {open[i] && (
                    <div id={`edit-${i}`} className="mt-3 space-y-2">
                      <label className="block text-xs font-medium text-muted">
                        LaTeX baris {i + 1}
                        <input
                          type="text"
                          value={edits[i] ?? ""}
                          onChange={(e) => setEdit(i, e.target.value)}
                          onClick={(e) => e.stopPropagation()}
                          className="mt-1 block w-full rounded-md border border-line-strong bg-card px-2 py-1.5 font-mono text-sm text-ink focus:border-accent focus:outline-2 focus:outline-accent/30"
                        />
                      </label>
                      {alts.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="text-xs text-muted">Bacaan lain:</span>
                          {alts.map((c, k) => (
                            <button
                              key={k}
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setEdit(i, c.latex);
                              }}
                              title={c.latex}
                              className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-line bg-paper px-2.5 py-0.5 text-sm hover:border-accent hover:bg-accent-soft"
                            >
                              <span className="min-w-0 truncate">
                                <Latex tex={c.latex} />
                              </span>
                              <span className="shrink-0 text-xs text-muted tabular-nums">
                                {Math.round(c.prob * 100)}%
                              </span>
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </li>
            );
          })}
        </ol>
      </div>

      {err && !changed && (
        <div role="alert" className="rounded-lg border border-err/30 bg-err-soft px-3 py-2 text-sm text-err">
          {err}
        </div>
      )}

      {result.image_id && (
        <details className="group rounded-xl border border-line bg-card p-4">
          <summary className="cursor-pointer font-semibold marker:text-muted">
            Simpan sebagai data uji <span className="font-normal text-muted">(untuk pengembang)</span>
          </summary>
          <p className="mt-2 text-sm text-muted tabular-nums">Jumlah sampel tersimpan: {sampleCount ?? "-"}</p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <label className="text-sm font-medium">
              Baris salah pertama (sebenarnya)
              <select
                value={truth}
                onChange={(e) => setTruth(e.target.value)}
                className="mt-1 block w-full rounded-md border border-line-strong bg-card px-2 py-1.5"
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
                className="mt-1 block w-full rounded-md border border-line-strong bg-card px-2 py-1.5"
              />
            </label>
          </div>
          <div className="mt-3 flex items-center gap-3">
            <button
              type="button"
              onClick={doSave}
              disabled={busy}
              className="rounded-lg bg-ink px-4 py-2 font-semibold text-white hover:bg-ink/85 disabled:bg-line-strong"
            >
              Simpan sebagai data uji
            </button>
            {saved && (
              <span role="status" className="text-sm font-medium text-ok">
                Tersimpan.
              </span>
            )}
          </div>
        </details>
      )}

      {changed > 0 && (
        <div className="animate-rise fixed inset-x-0 bottom-0 z-20 border-t border-line bg-card/95 shadow-[0_-4px_16px_rgb(0_0_0/0.06)] backdrop-blur">
          <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-3 px-4 py-3 sm:px-6">
            <span className="text-sm text-muted tabular-nums">{changed} baris diubah</span>
            {err && (
              <span role="alert" className="text-sm text-err">
                {err}
              </span>
            )}
            <div className="ml-auto flex gap-2">
              <button
                type="button"
                onClick={() => {
                  setEdits(original);
                  setErr(null);
                }}
                disabled={busy}
                className="rounded-lg px-4 py-2 text-sm font-semibold text-muted hover:bg-paper hover:text-ink"
              >
                Batalkan
              </button>
              <button
                type="button"
                onClick={doRegrade}
                disabled={busy}
                className="inline-flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-white hover:bg-accent-hover disabled:bg-line-strong"
              >
                {busy && <Spinner />}
                {busy ? "Memproses…" : "Periksa ulang"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
