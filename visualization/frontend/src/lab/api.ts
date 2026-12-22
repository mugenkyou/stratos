/** Types and calls of the Lab API (stratos/server/lab.py). */

export interface Options {
  can_run: boolean;
  presets: string[];
  radiation: string[];
  faults: string[];
  controllers: { id: string; track: string }[];
  limits: { episodes: number; max_steps: number; total_steps: number };
  tracks: Record<string, { engine: { max_steps: number }; scenario: Record<string, unknown> }>;
}
export interface Status {
  run_id: string;
  status: "queued" | "running" | "completed" | "partial" | "cancelled" | "failed";
  error: string | null;
  done: number;
  total: number;
  finished: string[];
  controllers: string[];
  seeds: number[];
}
export interface Stat { n: number; mean: number | null; ci95: [number, number] | null }
export interface Result {
  track: string;
  episodes: number;
  n_failed: number;
  faults: Record<string, number>;
  metrics: Record<string, Stat>;
  versus?: { reference: string; metrics: Record<string, Stat> };
}
export interface Details {
  meta: { manifest: Manifest; fingerprint: string; status: string };
  results: { controllers: Record<string, Result> };
}
export interface Manifest {
  name: string;
  engine: { preset: string; max_steps: number };
  scenario: Record<string, unknown>;
  seeds: { start: number; count: number } | number[];
  controllers: { id: string }[];
}
export interface Fault {
  fault: string;
  step: number;
  severity: number;
  outcome: string;
  resolved_at: number | null;
  steps_to_recovery: number | null;
}
export interface Episode {
  controller: string;
  seed: number;
  status: string;
  error: string | null;
  terminated: boolean;
  reason: string;
  telemetry: Record<string, number[]>;
  actions: (string | null)[];
  rewards: Record<string, (number | null)[]>;
  latency_ms: (number | null)[];
  decisions: (string | null)[];
  diagnoses: Record<string, Record<string, string | number | null>>;
  truth: Record<string, number[]> | null;
  faults: Fault[] | null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/${path}`, init);
  } catch {
    throw new Error("The server cannot be reached. Is `stratos serve` still running?");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    throw new Error(
      Array.isArray(detail)
        ? detail.map((d) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ")
        : (detail ?? `The server answered ${response.status}.`),
    );
  }
  return body as T;
}

const id = encodeURIComponent;
export const api = {
  options: () => request<Options>("options"),
  runs: () => request<{ run_id: string; name: string; status: string }[]>("runs"),
  status: (run: string) => request<Status>(`runs/${id(run)}/status`),
  details: (run: string) => request<Details>(`runs/${id(run)}`),
  episode: (run: string, controller: string, seed: number, audit: boolean) =>
    request<Episode>(`runs/${id(run)}/episode?controller=${id(controller)}&seed=${seed}&audit=${audit}`),
  create: (experiment: unknown) =>
    request<{ run_id: string }>("runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(experiment),
    }),
  cancel: (run: string) => request<unknown>(`runs/${id(run)}/cancel`, { method: "POST" }),
  file: (run: string, name: string) => `/api/runs/${id(run)}/files/${name}`,
  events: (run: string) => new EventSource(`/api/runs/${id(run)}/events`),
};
