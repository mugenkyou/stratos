/** Messages from stratos/server/dashboard.py. */

export type FlagKey = "seu" | "latchup" | "thermal" | "memory" | "power";

export type Truth = {
  flags: Record<FlagKey, boolean>;
  probabilities: Record<string, number> | null;
  /** Faults whose telemetry returned to range and stayed there. */
  recovered: number;
  open: number | null;
  new_faults: { fault: string; step: number; severity: number }[];
  recoveries: { fault: string; step: number; steps_to_recovery: number }[];
};

export type Frame = {
  error?: string;
  reset?: boolean;
  mode: "sandbox" | "replay";
  step: number;
  episode: number;
  frames?: number;
  controller: string;
  track: "telemetry" | "privileged";
  telemetry: Record<string, number>;
  reward: number;
  total_reward: number;
  action: string | null;
  action_name: string | null;
  action_id: number | null;
  reason: string;
  uncertainty: { fault?: string; confidence?: number | string } | null;
  terminated: boolean;
  truncated: boolean;
  end_reason?: string;
  radiation_profile: string;
  radiation_intensity: number | null;
  /** Hidden simulator state for the operator. Null in a replay without audit. */
  truth: Truth | null;
};

export const NO_FLAGS: Record<FlagKey, boolean> = {
  seu: false,
  latchup: false,
  thermal: false,
  memory: false,
  power: false,
};

export type Status = { version: string; sandbox: boolean; controllers: string[]; faults: string[] };

/** Fill a <select> with the controllers this server offers. */
export async function loadControllers(select: HTMLSelectElement): Promise<void> {
  const response = await fetch("/api/status");
  if (!response.ok) return;
  const status = (await response.json()) as Status;
  select.replaceChildren(...status.controllers.map((name) => new Option(name, name)));
}

/** Turn off every control that would change a simulation. */
export function applyMode(frame: Frame): void {
  const replay = frame.mode === "replay";
  document.body.classList.toggle("read-only", replay);
  document.querySelectorAll<HTMLInputElement>("[data-sandbox]").forEach((el) => {
    el.disabled = replay;
    el.title = replay ? "Stored run: read-only" : el.dataset.title ?? el.title;
  });
  const badge = document.getElementById("mode-badge");
  if (badge) {
    badge.textContent = replay
      ? `REPLAY, READ-ONLY: ${frame.controller}, seed ${frame.episode}, step ${frame.step} of ${(frame.frames ?? 1) - 1}`
      : "SANDBOX: not a benchmark result";
  }
}
