"use client";

import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from "react";
import {
  type GradeResult,
  type Health,
  getHealth,
  getSampleCount,
  gradeImage,
  regrade,
} from "@/lib/api";
import ResultView from "@/components/ResultView";
import Latex from "@/components/Latex";
import { Camera, Spinner, Upload } from "@/components/Icons";

type Tab = "foto" | "ketik";
const TABS: { id: Tab; label: string }[] = [
  { id: "foto", label: "Unggah foto" },
  { id: "ketik", label: "Mode ketik" },
];
const EXAMPLE = "2x+3=7\n2x=4\nx=3";

function fmtSize(b: number) {
  return b < 1024 * 1024 ? `${Math.round(b / 1024)} KB` : `${(b / 1024 / 1024).toFixed(1)} MB`;
}

function StatusPill({ health, err }: { health: Health | null; err: boolean }) {
  const smoke = health?.checkpoint?.toLowerCase().includes("smoke");
  const [dot, label, title] = err
    ? ["bg-err", "API offline", "Server API tidak dapat dihubungi."]
    : !health
      ? ["bg-line-strong", "Menghubungkan…", ""]
      : !health.model_loaded
        ? ["bg-warn", "OCR belum dimuat", "Hanya Mode ketik yang tersedia."]
        : smoke
          ? ["bg-warn", "Model uji coba", "Model smoke: pembacaan tulisan tangan belum akurat."]
          : ["bg-ok", "Siap", health.checkpoint ?? ""];
  return (
    <span
      title={title || undefined}
      className="inline-flex shrink-0 items-center gap-2 rounded-full border border-line bg-card px-3 py-1 text-xs font-medium text-muted"
    >
      <span className={`h-2 w-2 rounded-full ${dot}`} aria-hidden="true" />
      <span className="sr-only">Status: </span>
      {label}
    </span>
  );
}

function Skeleton() {
  return (
    <div role="status" aria-label="Sedang memproses" className="mt-8 space-y-3">
      {[0, 1, 2].map((i) => (
        <div key={i} className="flex animate-pulse gap-3 rounded-xl border border-line bg-card p-4">
          <div className="h-7 w-7 rounded-full bg-line" />
          <div className="flex-1 space-y-2">
            <div className="h-3 w-20 rounded bg-line" />
            <div className="h-5 w-2/3 rounded bg-line" />
          </div>
        </div>
      ))}
      <span className="sr-only">Sedang memproses, mohon tunggu…</span>
    </div>
  );
}

export default function Home() {
  const [tab, setTab] = useState<Tab>("foto");
  const [health, setHealth] = useState<Health | null>(null);
  const [healthErr, setHealthErr] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<GradeResult | null>(null);
  const [resultKey, setResultKey] = useState(0);
  const [loading, setLoading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [text, setText] = useState("");
  const [sampleCount, setSampleCount] = useState<number | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);
  const tabRefs = useRef<Record<Tab, HTMLButtonElement | null>>({ foto: null, ketik: null });

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealthErr(true));
    getSampleCount()
      .then((r) => setSampleCount(r.count))
      .catch(() => {});
  }, []);

  const pick = useCallback((f: File | undefined | null) => {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("File harus berupa gambar (JPG, PNG, atau WebP).");
      return;
    }
    setError(null);
    setResult(null);
    setFile(f);
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old);
      return URL.createObjectURL(f);
    });
  }, []);

  function clearFile() {
    setFile(null);
    setResult(null);
    setError(null);
    setPreview((old) => {
      if (old) URL.revokeObjectURL(old);
      return null;
    });
    if (fileRef.current) fileRef.current.value = "";
    if (camRef.current) camRef.current.value = "";
  }

  function show(r: GradeResult) {
    setResult(r);
    setResultKey((k) => k + 1);
  }

  async function submitImage() {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      show(await gradeImage(file));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Terjadi kesalahan.");
    } finally {
      setLoading(false);
    }
  }

  const typedLines = text.split("\n").map((l) => l.trim()).filter(Boolean);

  async function submitText() {
    if (!typedLines.length) {
      setError("Masukkan minimal satu baris LaTeX.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      show(await regrade(typedLines));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Terjadi kesalahan.");
    } finally {
      setLoading(false);
    }
  }

  function switchTab(t: Tab) {
    setTab(t);
    setResult(null);
    setError(null);
  }

  function onTabKey(e: KeyboardEvent<HTMLButtonElement>) {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    const next: Tab = tab === "foto" ? "ketik" : "foto";
    switchTab(next);
    tabRefs.current[next]?.focus();
  }

  const smoke = health?.checkpoint?.toLowerCase().includes("smoke");
  const ocrOff = health !== null && !health.model_loaded;

  const errorBox = error && (
    <div
      role="alert"
      className="animate-rise rounded-lg border border-err/30 bg-err-soft px-3 py-2 text-sm text-err"
    >
      {error}
    </div>
  );

  const primaryBtn = (onClick: () => void, disabled: boolean) => (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-accent px-6 py-2.5 font-semibold text-white shadow-sm transition-colors hover:bg-accent-hover focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:bg-line-strong sm:w-auto"
    >
      {loading && <Spinner />}
      {loading ? "Memeriksa…" : "Periksa jawaban"}
    </button>
  );

  return (
    <main className="mx-auto w-full max-w-6xl flex-1 px-4 pt-8 pb-28 sm:px-6">
      <header className="mb-6 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight sm:text-3xl">
            Pemeriksa Langkah Matematika
          </h1>
          <p className="mt-1 max-w-xl text-muted">
            Unggah foto solusi tulisan tangan, temukan baris pertama yang salah, dan lihat koreksinya.
          </p>
        </div>
        <StatusPill health={health} err={healthErr} />
      </header>

      {healthErr && (
        <div role="alert" className="mb-4 rounded-lg border border-err/30 bg-err-soft p-3 text-sm text-err">
          Server API tidak dapat dihubungi. Jalankan <code className="font-mono">uvicorn api.main:app</code>{" "}
          lalu muat ulang halaman.
        </div>
      )}

      <div className="rounded-2xl border border-line bg-card/90 p-4 shadow-sm backdrop-blur-sm sm:p-6">
        <div
          role="tablist"
          aria-label="Cara memasukkan jawaban"
          className="mb-5 inline-flex rounded-lg bg-paper p-1 ring-1 ring-line"
        >
          {TABS.map(({ id, label }) => (
            <button
              key={id}
              ref={(el) => {
                tabRefs.current[id] = el;
              }}
              role="tab"
              id={`tab-${id}`}
              aria-selected={tab === id}
              aria-controls={`panel-${id}`}
              tabIndex={tab === id ? 0 : -1}
              onClick={() => switchTab(id)}
              onKeyDown={onTabKey}
              className={`rounded-md px-4 py-1.5 text-sm font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-accent ${
                tab === id ? "bg-card text-ink shadow-sm" : "text-muted hover:text-ink"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {tab === "foto" ? (
          <section id="panel-foto" role="tabpanel" aria-labelledby="tab-foto" className="space-y-4">
            {ocrOff && (
              <p className="rounded-lg bg-warn-soft px-3 py-2 text-sm text-warn">
                Model OCR belum dimuat di server. Gunakan Mode ketik.
              </p>
            )}
            {!file ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  pick(e.dataTransfer.files?.[0]);
                }}
                className={`rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors ${
                  dragging ? "border-accent bg-accent-soft" : "border-line-strong bg-paper/60"
                }`}
              >
                <Upload className="mx-auto mb-3 text-3xl text-muted" />
                <p className="mb-4 font-medium">
                  {dragging ? "Lepas untuk mengunggah" : "Seret dan lepas foto jawaban di sini, atau"}
                </p>
                <div className="flex flex-wrap justify-center gap-2">
                  <button
                    type="button"
                    onClick={() => fileRef.current?.click()}
                    className="rounded-lg bg-ink px-4 py-2 font-semibold text-white transition-colors hover:bg-ink/85 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
                  >
                    Pilih file
                  </button>
                  <button
                    type="button"
                    onClick={() => camRef.current?.click()}
                    className="inline-flex items-center gap-2 rounded-lg border border-line-strong bg-card px-4 py-2 font-semibold transition-colors hover:bg-paper focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
                  >
                    <Camera /> Ambil foto
                  </button>
                </div>
                <p className="mt-4 text-xs text-muted">JPG, PNG, atau WebP. Satu langkah per baris.</p>
              </div>
            ) : (
              <div className="animate-rise flex items-center gap-4 rounded-xl border border-line bg-paper/60 p-3">
                {preview && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={preview}
                    alt="Pratinjau foto"
                    className="h-20 w-20 shrink-0 rounded-lg border border-line bg-card object-cover"
                  />
                )}
                <div className="min-w-0 flex-1">
                  <p className="truncate font-medium">{file.name}</p>
                  <p className="text-sm text-muted tabular-nums">{fmtSize(file.size)}</p>
                </div>
                <div className="flex shrink-0 flex-col gap-1 sm:flex-row">
                  <button
                    type="button"
                    onClick={() => fileRef.current?.click()}
                    className="rounded-md px-3 py-1.5 text-sm font-semibold text-accent hover:bg-accent-soft"
                  >
                    Ganti foto
                  </button>
                  <button
                    type="button"
                    onClick={clearFile}
                    className="rounded-md px-3 py-1.5 text-sm font-semibold text-muted hover:bg-line/60 hover:text-ink"
                  >
                    Hapus
                  </button>
                </div>
              </div>
            )}
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              className="sr-only"
              aria-label="Pilih file gambar"
              onChange={(e) => pick(e.target.files?.[0])}
            />
            <input
              ref={camRef}
              type="file"
              accept="image/*"
              capture="environment"
              className="sr-only"
              aria-label="Ambil foto dengan kamera"
              onChange={(e) => pick(e.target.files?.[0])}
            />

            {preview && !result && !loading && (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={preview}
                alt="Foto yang akan diperiksa"
                className="max-h-96 w-full rounded-xl border border-line bg-card object-contain"
              />
            )}

            {errorBox}
            <div className="flex flex-wrap items-center gap-3">
              {primaryBtn(submitImage, !file || loading)}
              {health?.model_loaded && smoke && (
                <span className="text-sm text-warn">Model uji coba: hasil OCR belum akurat.</span>
              )}
            </div>
          </section>
        ) : (
          <section id="panel-ketik" role="tabpanel" aria-labelledby="tab-ketik" className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <label className="font-medium" htmlFor="latex-input">
                Tempel LaTeX, satu langkah per baris
              </label>
              <button
                type="button"
                onClick={() => setText(EXAMPLE)}
                className="rounded-md px-2 py-1 text-sm font-semibold text-accent hover:bg-accent-soft"
              >
                Coba contoh
              </button>
            </div>
            <div className="grid gap-3 md:grid-cols-2">
              <textarea
                id="latex-input"
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                    e.preventDefault();
                    if (!loading) submitText();
                  }
                }}
                rows={8}
                placeholder={EXAMPLE}
                aria-describedby="latex-hint"
                className="block w-full rounded-lg border border-line-strong bg-card p-3 font-mono text-sm leading-6 focus:border-accent focus:outline-2 focus:outline-accent/30"
              />
              <div
                aria-label="Pratinjau"
                className="min-h-32 rounded-lg border border-line bg-paper/60 p-3"
              >
                <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">Pratinjau</p>
                {typedLines.length ? (
                  <ol className="space-y-1.5">
                    {typedLines.map((l, i) => (
                      <li key={i} className="flex items-baseline gap-3">
                        <span className="w-5 text-right font-mono text-xs text-muted tabular-nums">{i + 1}</span>
                        <span className="min-w-0 overflow-x-auto text-lg">
                          <Latex tex={l} />
                        </span>
                      </li>
                    ))}
                  </ol>
                ) : (
                  <p className="text-sm text-muted">Langkah yang diketik akan tampil di sini.</p>
                )}
              </div>
            </div>
            <p id="latex-hint" className="text-xs text-muted">
              Tekan <kbd className="rounded border border-line bg-paper px-1 font-mono">Ctrl</kbd>/
              <kbd className="rounded border border-line bg-paper px-1 font-mono">⌘</kbd> +{" "}
              <kbd className="rounded border border-line bg-paper px-1 font-mono">Enter</kbd> untuk memeriksa.
            </p>
            {errorBox}
            {primaryBtn(submitText, loading)}
          </section>
        )}
      </div>

      {loading && <Skeleton />}

      {result && !loading && (
        <section className="mt-8" aria-label="Hasil">
          <ResultView
            key={resultKey}
            result={result}
            imageUrl={tab === "foto" ? preview : null}
            onResult={show}
            sampleCount={sampleCount}
            onSampleCount={setSampleCount}
          />
        </section>
      )}
    </main>
  );
}
