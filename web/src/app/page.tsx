"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  type GradeResult,
  type Health,
  getHealth,
  getSampleCount,
  gradeImage,
  regrade,
} from "@/lib/api";
import ResultView from "@/components/ResultView";

type Tab = "foto" | "ketik";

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

  async function submitText() {
    const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
    if (!lines.length) {
      setError("Masukkan minimal satu baris LaTeX.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      show(await regrade(lines));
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

  const smoke = health?.checkpoint?.toLowerCase().includes("smoke");
  const tabCls = (t: Tab) =>
    `rounded-t-lg px-4 py-2 text-sm font-semibold border-b-2 ${
      tab === t
        ? "border-blue-700 text-blue-800"
        : "border-transparent text-slate-600 hover:text-slate-900"
    }`;

  return (
    <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6">
      <header className="mb-4">
        <h1 className="text-2xl font-bold">Pemeriksa Langkah Matematika</h1>
        <p className="text-slate-700">
          Unggah foto solusi tulisan tangan, dan temukan baris pertama yang salah.
        </p>
      </header>

      {healthErr && (
        <div role="alert" className="mb-3 rounded-lg border border-red-300 bg-red-50 p-3 text-red-900">
          Server API tidak dapat dihubungi.
        </div>
      )}
      {health && !health.model_loaded && (
        <div role="alert" className="mb-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-amber-900">
          Model OCR belum dimuat. Gunakan Mode ketik atau muat checkpoint di server.
        </div>
      )}
      {health?.model_loaded && smoke && (
        <div role="alert" className="mb-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-amber-900">
          Peringatan: model OCR adalah model uji coba (smoke), hasil pembacaan tulisan tangan belum
          akurat.
        </div>
      )}
      {error && (
        <div role="alert" className="mb-3 rounded-lg border border-red-300 bg-red-50 p-3 text-red-900">
          {error}
        </div>
      )}

      <div role="tablist" className="mb-4 flex gap-2 border-b border-slate-300">
        <button role="tab" aria-selected={tab === "foto"} className={tabCls("foto")} onClick={() => switchTab("foto")}>
          Unggah foto
        </button>
        <button role="tab" aria-selected={tab === "ketik"} className={tabCls("ketik")} onClick={() => switchTab("ketik")}>
          Mode ketik
        </button>
      </div>

      {tab === "foto" ? (
        <section className="space-y-4">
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
            className={`rounded-lg border-2 border-dashed p-6 text-center ${
              dragging ? "border-blue-600 bg-blue-50" : "border-slate-400 bg-white"
            }`}
          >
            <p className="mb-3 text-slate-800">Seret dan lepas foto di sini, atau</p>
            <div className="flex flex-wrap justify-center gap-2">
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="rounded-lg bg-slate-800 px-4 py-2 font-semibold text-white hover:bg-slate-900"
              >
                Pilih file
              </button>
              <button
                type="button"
                onClick={() => camRef.current?.click()}
                className="rounded-lg border border-slate-500 bg-white px-4 py-2 font-semibold text-slate-900 hover:bg-slate-100"
              >
                Ambil foto
              </button>
            </div>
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
            {file && <p className="mt-3 break-all text-sm text-slate-700">{file.name}</p>}
          </div>

          {preview && !result && (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={preview}
              alt="Pratinjau foto"
              className="max-h-96 w-full rounded-lg border border-slate-300 bg-white object-contain"
            />
          )}

          <button
            type="button"
            onClick={submitImage}
            disabled={!file || loading}
            className="rounded-lg bg-blue-700 px-6 py-2.5 font-semibold text-white hover:bg-blue-800 disabled:cursor-not-allowed disabled:bg-slate-400"
          >
            {loading ? "Memeriksa..." : "Periksa"}
          </button>
        </section>
      ) : (
        <section className="space-y-3">
          <label className="block font-medium" htmlFor="latex-input">
            Tempel LaTeX, satu langkah per baris
          </label>
          <textarea
            id="latex-input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={7}
            placeholder={"2x+3=7\n2x=4\nx=3"}
            className="block w-full rounded-lg border border-slate-400 bg-white p-3 font-mono text-sm"
          />
          <button
            type="button"
            onClick={submitText}
            disabled={loading}
            className="rounded-lg bg-blue-700 px-6 py-2.5 font-semibold text-white hover:bg-blue-800 disabled:bg-slate-400"
          >
            {loading ? "Memeriksa..." : "Periksa"}
          </button>
        </section>
      )}

      {loading && (
        <p role="status" className="mt-4 flex items-center gap-2 text-slate-700">
          <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-blue-700 border-t-transparent" />
          Sedang memproses, mohon tunggu...
        </p>
      )}

      {result && (
        <section className="mt-6" aria-label="Hasil">
          <ResultView
            key={resultKey}
            result={result}
            imageUrl={tab === "foto" ? preview : null}
            onResult={show}
            onError={setError}
            sampleCount={sampleCount}
            onSampleCount={setSampleCount}
          />
        </section>
      )}
    </main>
  );
}
