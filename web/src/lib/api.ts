export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type LineStatus = "given" | "ok" | "error" | "ok_after_error" | "unparseable";

export interface Candidate {
  latex: string;
  prob: number;
}

export interface LineResult {
  index: number;
  bbox: [number, number, number, number] | null;
  latex: string;
  confidence: number | null;
  candidates: Candidate[];
  used_alternative: boolean;
  status: LineStatus;
  message: string;
  correction: string | null;
}

export interface GradeResult {
  image_size: [number, number] | null;
  first_error_line: number | null;
  num_lines: number;
  lines: LineResult[];
  image_id?: string;
  timing_ms?: number;
}

export interface Health {
  status: string;
  model_loaded: boolean;
  checkpoint: string | null;
}

export class ApiError extends Error {}

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Permintaan gagal (HTTP ${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (Array.isArray(body?.detail)) detail = "Data permintaan tidak valid.";
    } catch {
      /* ignore */
    }
    throw new ApiError(detail);
  }
  return (await res.json()) as T;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError("Tidak dapat terhubung ke server. Pastikan API berjalan.");
  }
  return parse<T>(res);
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const getHealth = () => request<Health>("/health");

export function gradeImage(file: File): Promise<GradeResult> {
  const fd = new FormData();
  fd.append("file", file);
  return request<GradeResult>("/api/grade", { method: "POST", body: fd });
}

export const regrade = (lines: string[], imageId?: string) =>
  request<GradeResult>("/api/regrade", json({ lines, image_id: imageId ?? null }));

export interface SamplePayload {
  image_id: string;
  lines: { bbox: number[] | null; latex: string }[];
  first_error_line: number | null;
  notes: string;
}

export const saveSample = (p: SamplePayload) =>
  request<{ saved: boolean; count: number }>("/api/samples", json(p));

export const getSampleCount = () => request<{ count: number }>("/api/samples/count");
