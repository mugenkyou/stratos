import { api, type Details, type Episode, type Options, type Stat, type Status } from "./api";
import { ActionChart, el, LineChart, number, type Mark } from "./chart";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const form = $<HTMLFormElement>("form");
const COLORS = ["var(--series-a)", "var(--series-b)"];
const ACTIVE = ["queued", "running"];

const METRICS: [string, string, number][] = [
  ["recovery_rate", "Recovery rate", 3],
  ["steps_to_recovery", "Steps to recovery", 1],
  ["survival", "Survival", 3],
  ["min_battery", "Lowest battery (hidden)", 3],
  ["unsafe_action_rate", "Unsafe action rate", 4],
  ["diagnoses", "Diagnoses per episode", 1],
  ["decision_latency_ms", "Decision time (ms)", 3],
  ["mission_grade", "Mission grade (historical)", 3],
];
const PUBLIC_CHARTS: [string, string][] = [
  ["battery_soc", "Battery charge sensor (0 to 1)"],
  ["cpu_temperature", "Computer temperature (0 to 1)"],
  ["power_temperature", "Power regulator temperature (0 to 1)"],
  ["memory_integrity", "Memory integrity (0 to 1)"],
  ["cpu_load", "Computer load (0 to 1)"],
  ["voltage", "Bus voltage (0 to 1)"],
];
const HIDDEN_CHARTS: [string, string][] = [
  ["battery_level", "Hidden: battery that ends the mission below 0.10"],
  ["temperature", "Hidden: temperature that ends the mission above 0.90"],
  ["cpu_health", "Hidden: computer health"],
  ["communication_health", "Hidden: link quality"],
];

let options: Options;
let status: Status | null = null;
let events: EventSource | null = null;
let charts: (LineChart | ActionChart)[] = [];
let episodes: Episode[] = [];
let position = 0;
let timer = 0;
let loading = 0;

const field = (name: string) => form.elements.namedItem(name) as HTMLInputElement;
const fill = (select: HTMLSelectElement, values: string[], labels = values) =>
  select.append(...values.map((v, i) => new Option(labels[i], v)));
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

// --- configuration ---------------------------------------------------------

function buildForm(): void {
  fill(field("preset") as unknown as HTMLSelectElement, options.presets);
  field("preset").value = "default_v1";
  fill(field("track") as unknown as HTMLSelectElement, Object.keys(options.tracks),
       Object.keys(options.tracks).map((t) => `Benchmark: ${t}`));
  fill(field("radiation") as unknown as HTMLSelectElement, options.radiation);
  field("radiation").value = "medium";
  const names = options.controllers.map((c) => (c.track === "privileged" ? `${c.id} (sees hidden truth)` : c.id));
  for (const [i, side] of ["a", "b"].entries()) {
    const select = field(side) as unknown as HTMLSelectElement;
    fill(select, options.controllers.map((c) => c.id), names);
    const wanted = ["no_action", "heuristic"][i];
    if (options.controllers.some((c) => c.id === wanted)) select.value = wanted;
    else select.selectedIndex = Math.min(i, select.length - 1);
  }
  $("faults").append(...options.faults.map((fault) => {
    const label = el("label");
    const box = Object.assign(el("input"), { type: "checkbox", name: "fault", value: fault, checked: true });
    label.append(box, fault);
    return label;
  }));
  field("max_steps").max = String(options.limits.max_steps);
  field("count").max = String(Math.floor(options.limits.episodes / 2));
  for (const name of ["count", "max_steps"]) {
    field(name).value = String(Math.min(Number(field(name).value), Number(field(name).max)));
  }
  if (!options.can_run) {
    form.querySelectorAll("fieldset").forEach((f) => (f.disabled = true));
    form.querySelector<HTMLButtonElement>(".primary")!.disabled = true;
    $("form-error").textContent = "This server is read-only: open a stored run instead.";
  }
}

function addInjection(): void {
  const row = el("div", "", "injection");
  const fault = el("select");
  fault.setAttribute("aria-label", "Fault");
  fill(fault, options.faults);
  const step = Object.assign(el("input"), { type: "number", min: "1", value: "20", title: "Step" });
  step.setAttribute("aria-label", "Step");
  const severity = Object.assign(el("input"), { type: "number", min: "1", max: "3", value: "2", title: "Severity 1 to 3" });
  severity.setAttribute("aria-label", "Severity");
  const remove = Object.assign(el("button", "×"), { type: "button" });
  remove.setAttribute("aria-label", "Remove this fault");
  remove.addEventListener("click", () => row.remove());
  row.append(fault, step, severity, remove);
  $("injections").append(row);
}

function readForm(): unknown {
  const optional = (name: string) => (field(name).value === "" ? undefined : Number(field(name).value));
  const track = field("track").value;
  const initial = { battery: optional("battery"), temperature: optional("temperature") };
  const own = Object.values(initial).some((v) => v !== undefined);
  const scenario: Record<string, unknown> = track
    ? { ...options.tracks[track].scenario, ...(own ? { initial } : {}) }
    : {
        radiation: field("radiation").value,
        fault_types: [...form.querySelectorAll<HTMLInputElement>('[name="fault"]:checked')].map((b) => b.value),
        injections: [...document.querySelectorAll(".injection")].map((row) => {
          const [fault, step, severity] = row.querySelectorAll<HTMLInputElement>("select, input");
          return { fault: fault.value, step: Number(step.value), severity: Number(severity.value) };
        }),
        initial,
      };
  scenario.diagnosis_noise = Number(field("noise").value);
  const [a, b] = [field("a").value, field("b").value];
  if (a === b) throw new Error("Choose two different strategies.");
  return {
    name: `${a} vs ${b}`, scenario, controllers: [a, b],
    engine: { preset: field("preset").value, max_steps: Number(field("max_steps").value) },
    seeds: { start: Number(field("seed").value), count: Number(field("count").value) },
  };
}

// --- one run ---------------------------------------------------------------

async function open(run: string, seed?: number): Promise<void> {
  events?.close();
  stop();
  status = null;
  episodes = [];
  $("results").replaceChildren();
  $("episode").hidden = true;
  $("run-error").textContent = "";
  $("empty").hidden = !!run;
  $("run").hidden = !run;
  $<HTMLSelectElement>("runs").value = run;
  history.replaceState(null, "", run ? `?run=${encodeURIComponent(run)}${seed === undefined ? "" : `&seed=${seed}`}` : "?");
  if (!run) return;
  $("title").textContent = run;
  $("subtitle").textContent = "";
  $("files").replaceChildren(...[
    ["manifest.json", "Exact settings (manifest.json)"], ["results.json", "Statistics (results.json)"],
    ["steps.csv", "Public log (CSV)"], ["steps.parquet", "Public log (Parquet)"],
    ["audit.parquet", "Hidden truth (Parquet)"], ["faults.parquet", "Fault events, hidden truth (Parquet)"],
    ["run.json", "Versions and checksums (run.json)"],
  ].map(([name, label]) => {
    const item = el("li");
    item.append(Object.assign(el("a", label), { href: api.file(run, name), download: `${run}-${name}` }));
    return item;
  }));
  try {
    await update(await api.status(run), seed);
  } catch (error) {
    $("run-error").textContent = message(error);
    $("progress").hidden = true;
    return;
  }
  if (!status || !ACTIVE.includes((status as Status).status)) return;
  events = api.events(run);
  events.onmessage = (event) => void update(JSON.parse(event.data));
  events.onerror = () => {
    if (!status || ACTIVE.includes(status.status)) $("run-error").textContent = "Connection lost, trying again…";
  };
}

async function update(now: Status, seed?: number): Promise<void> {
  const active = ACTIVE.includes(now.status);
  status = now;
  if (!active) events?.close();
  $("run-error").textContent = now.error ?? "";
  $("cancel").hidden = !active;
  $("share").hidden = active;
  document.querySelector<HTMLElement>(".menu")!.hidden = active;
  $("progress").hidden = now.status === "completed";
  Object.assign($<HTMLProgressElement>("bar"), { max: now.total, value: now.done });
  $("count").textContent = {
    queued: "Waiting for another run to finish",
    running: `${now.done} of ${now.total} episodes finished`,
    partial: `Stopped: ${now.done} of ${now.total} episodes were kept`,
    cancelled: "Cancelled before an episode finished",
    failed: "The run failed", completed: "",
  }[now.status];
  $("name-a").textContent = now.controllers[0];
  $("name-b").textContent = now.controllers[1] ?? "";
  $("name-b").previousElementSibling!.classList.toggle("b", now.controllers.length > 1);

  // Episodes that both strategies have finished can be inspected during the run.
  const select = $<HTMLSelectElement>("seed");
  const done = new Set(now.finished);
  const ready = now.seeds.filter((s) => now.controllers.slice(0, 2).every((c) => done.has(`${c}-${s}`)));
  const before = select.value;
  if (select.length !== ready.length || String(ready[0]) !== select.options[0]?.value || $("episode").hidden) {
    select.replaceChildren(...ready.map((s) => new Option(`Seed ${s}`, String(s))));
    if (ready.includes(Number(before)) && before !== "") select.value = before;
    if (seed !== undefined && ready.includes(seed)) select.value = String(seed);
  }
  if (ready.length && $("episode").hidden) await showEpisode();
  if (["completed", "partial"].includes(now.status)) {
    try {
      showResults(await api.details(now.run_id));
    } catch (error) {
      $("run-error").textContent = message(error);
    }
    if (!active) void listRuns(now.run_id);
  }
}

function statText(stat: Stat | undefined, digits: number, signed = false): HTMLElement {
  const cell = el("td");
  const show = (v: number) => (signed && v > 0 ? "+" : "") + v.toFixed(digits);
  if (!stat || stat.mean === null) return Object.assign(cell, { textContent: "n/a" });
  cell.append(show(stat.mean));
  if (stat.ci95) cell.append(" ", el("small", `[${show(stat.ci95[0])}, ${show(stat.ci95[1])}]`));
  return cell;
}

function showResults(details: Details): void {
  const { manifest, fingerprint } = details.meta;
  const names = manifest.controllers.map((c) => c.id);
  const results = details.results.controllers;
  $("title").textContent = manifest.name;
  const radiation = Array.isArray(manifest.scenario.radiation)
    ? `radiation ${manifest.scenario.radiation.join(" to ")}` : `${manifest.scenario.radiation === "none" ? "no" : manifest.scenario.radiation} radiation`;
  $("subtitle").textContent =
    `${manifest.scenario.mission ? `${manifest.scenario.mission} mission` : radiation}, ${manifest.engine.preset}, ` +
    `at most ${manifest.engine.max_steps} steps. Settings ${fingerprint}`;

  const table = el("table");
  const head = table.createTHead().insertRow();
  head.append(el("th", "Mean [95% interval]"));
  names.forEach((name) => {
    const th = el("th", name);
    if (results[name]?.track === "privileged") th.append(" ", el("span", "sees hidden truth", "privileged"));
    head.append(th);
  });
  const second = results[names[1]];
  if (second?.versus) head.append(el("th", `${names[1]} minus ${second.versus.reference}`));
  const body = table.createTBody();
  for (const [key, label, digits] of METRICS) {
    if (names.every((n) => results[n]?.metrics[key]?.mean == null)) continue;
    const row = body.insertRow();
    row.append(el("td", label), ...names.map((n) => statText(results[n]?.metrics[key], digits)));
    if (second?.versus) row.append(statText(second.versus.metrics[key], digits, true));
  }
  const notes = [
    "Differences are paired by seed. If an interval contains 0, this experiment does not show which strategy is better.",
  ];
  if (names.some((n) => results[n]?.n_failed)) notes.push("Episodes that ended in an error count as lost.");
  const events = results[names[0]]?.faults ?? {};
  const total = Object.values(events).reduce((a, b) => a + b, 0);
  if (total) notes.push(`${total} faults per strategy; ${events.absorbed ?? 0} did no measurable damage to ${names[0]} and are not in its recovery rate.`);
  $("results").replaceChildren(table, ...notes.map((n) => el("p", n)));
}

// --- one episode -----------------------------------------------------------

async function showEpisode(): Promise<void> {
  if (!status) return;
  const seed = Number($<HTMLSelectElement>("seed").value);
  const audit = $<HTMLInputElement>("truth").checked;
  const ticket = ++loading;
  $("charts").style.opacity = "0.5";
  try {
    const run = status.run_id;
    const loaded = await Promise.all(status.controllers.slice(0, 2).map((c) => api.episode(run, c, seed, audit)));
    if (ticket !== loading) return;    // a newer request is on its way
    episodes = loaded;
    history.replaceState(null, "", `?run=${encodeURIComponent(run)}&seed=${seed}`);
    $("episode").hidden = false;
    draw();
  } catch (error) {
    $("run-error").textContent = message(error);
  } finally {
    if (ticket === loading) $("charts").style.opacity = "";
  }
}

function draw(): void {
  const last = Math.max(...episodes.map((e) => e.actions.length - 1));
  const marks: Mark[] = (episodes[0].faults ?? []).map((f) => ({ step: f.step, label: `${f.fault}, severity ${f.severity}` }));
  const lines = (key: string, source: "telemetry" | "truth") => episodes.map((e, i) => ({
    name: e.controller, color: COLORS[i], values: e[source]?.[key] ?? [],
  }));
  charts = [
    ...PUBLIC_CHARTS.map(([k, t]) => new LineChart(t, lines(k, "telemetry"), last, marks, go)),
    ...(episodes[0].truth ? HIDDEN_CHARTS.map(([k, t]) => new LineChart(t, lines(k, "truth"), last, marks, go)) : []),
    new ActionChart(episodes.map((e, i) => ({ name: e.controller, actions: e.actions, color: COLORS[i] })), last, marks, go),
  ];
  $("charts").replaceChildren(...charts.map((c) => c.node));
  $<HTMLInputElement>("step").max = String(last);
  $("table").replaceChildren();
  if ($("table").closest("details")!.open) stepTable();
  go(Math.min(position, last));
}

function go(step: number): void {
  position = step;
  $<HTMLInputElement>("step").value = String(step);
  $("at").textContent = `Step ${step} of ${$<HTMLInputElement>("step").max}`;
  charts.forEach((c) => c.at(step));
  $("inspector").replaceChildren(...episodes.map((e, i) => inspect(e, step, COLORS[i])));
}

function inspect(e: Episode, step: number, color: string): HTMLElement {
  const card = el("div", "", "card");
  const title = el("h3");
  const key = el("i", "", "key");
  key.style.background = color;
  title.append(key, ` ${e.controller}`);
  const list = el("dl");
  const add = (name: string, value: string) => list.append(el("dt", name), el("dd", value));
  const end = e.actions.length - 1;
  if (step >= end) {
    add("Episode ended", `step ${end}`);
    add("Why", e.error ?? (e.reason || e.status));
  } else {
    add("Action", e.actions[step] ?? "none");
    const decision = parse(e.decisions[step]);
    if (decision?.reason) add("Reason given", String(decision.reason));
    if (decision?.error) add("Controller error", String(decision.error));
    const report = e.diagnoses[step];
    if (report) {
      add("Diagnosis", `${report.top_fault} in ${report.subsystem}`);
      add("Confidence, trend", `${number(report.confidence as number, 2)}, ${report.trend}`);
      Object.entries(report).filter(([k, v]) => k.startsWith("p_") && v !== null)
        .forEach(([k, v]) => add(`P(${k.slice(2)})`, number(v as number, 2)));
    }
    Object.entries(e.rewards).forEach(([k, v]) => add(k.replaceAll("_", " "), number(v[step])));
    add("Decision time", `${number(e.latency_ms[step])} ms`);
  }
  for (const f of e.faults ?? []) {
    if (f.step > step + 1) continue;
    const text = { recovered: `recovered at step ${f.resolved_at}`, absorbed: "did no measurable damage",
                   unrecovered: "never recovered", not_reached: "after the mission was lost" }[f.outcome] ?? f.outcome;
    if (f.resolved_at === null || f.resolved_at >= step - 20) add(`${f.fault} at ${f.step}`, text);
  }
  card.append(title, list);
  return card;
}

function parse(text: string | null): Record<string, unknown> | null {
  try {
    return text ? JSON.parse(text) : null;
  } catch {
    return null;
  }
}

function stepTable(): void {
  const table = el("table");
  const head = table.createTHead().insertRow();
  head.append(el("th", "Step"));
  episodes.forEach((e) => ["action", ...PUBLIC_CHARTS.map(([k]) => k)].forEach((k) => head.append(el("th", `${e.controller}: ${k}`))));
  const body = table.createTBody();
  for (let t = 0; t <= Number($<HTMLInputElement>("step").max); t++) {
    const row = body.insertRow();
    row.append(el("td", String(t)));
    episodes.forEach((e) => {
      row.append(el("td", e.actions[t] ?? ""));
      PUBLIC_CHARTS.forEach(([k]) => row.append(el("td", t < e.telemetry[k].length ? number(e.telemetry[k][t]) : "")));
    });
  }
  $("table").replaceChildren(table);
}

function stop(): void {
  clearInterval(timer);
  timer = 0;
  $("play").textContent = "Play";
  $("play").setAttribute("aria-pressed", "false");
}

function play(): void {
  if (timer) return stop();
  const last = Number($<HTMLInputElement>("step").max);
  if (position >= last) go(0);
  $("play").textContent = "Pause";
  $("play").setAttribute("aria-pressed", "true");
  timer = window.setInterval(() => (position < last ? go(position + 1) : stop()), 100);
}

async function listRuns(selected = ""): Promise<void> {
  const select = $<HTMLSelectElement>("runs");
  const runs = await api.runs();
  select.replaceChildren(new Option("New experiment", ""),
    ...runs.map((r) => new Option(`${r.name} (${r.run_id.slice(0, 15)}, ${r.status})`, r.run_id)));
  select.value = selected;
}

// --- events ----------------------------------------------------------------

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  $("form-error").textContent = "";
  const button = form.querySelector<HTMLButtonElement>(".primary")!;
  button.disabled = true;
  try {
    const { run_id } = await api.create(readForm());
    await open(run_id);
    $("run").scrollIntoView({ block: "nearest" });
  } catch (error) {
    $("form-error").textContent = message(error);
  } finally {
    button.disabled = false;
  }
});
field("track").addEventListener("change", () => {
  const track = options.tracks[field("track").value];
  $("custom").hidden = !!track;
  if (track) {
    field("max_steps").value = String(track.engine.max_steps);
    field("noise").value = String(track.scenario.diagnosis_noise ?? 0.2);
    field("noise").dispatchEvent(new Event("input"));
  }
});
field("noise").addEventListener("input", () => ($("noise-value").textContent = `${Math.round(Number(field("noise").value) * 100)}%`));
$("add").addEventListener("click", addInjection);
$("runs").addEventListener("change", () => void open($<HTMLSelectElement>("runs").value));
$("cancel").addEventListener("click", () => status && api.cancel(status.run_id).catch((e) => ($("run-error").textContent = message(e))));
$("share").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(location.href);
    $("share").textContent = "Link copied";
  } catch {
    $("share").textContent = "Copy the address bar";
  }
  setTimeout(() => ($("share").textContent = "Copy link"), 2000);
});
$("seed").addEventListener("change", () => void showEpisode());
$("truth").addEventListener("change", () => void showEpisode());
$("step").addEventListener("input", () => go(Number($<HTMLInputElement>("step").value)));
$("play").addEventListener("click", play);
$("back").addEventListener("click", () => go(Math.max(0, position - 1)));
$("next").addEventListener("click", () => go(Math.min(Number($<HTMLInputElement>("step").max), position + 1)));
$("table").closest("details")!.addEventListener("toggle", (event) => {
  if ((event.target as HTMLDetailsElement).open && !$("table").childElementCount) stepTable();
});

try {
  options = await api.options();
  buildForm();
  await listRuns();
  const query = new URLSearchParams(location.search);
  const run = query.get("run");
  if (run) await open(run, query.has("seed") ? Number(query.get("seed")) : undefined);
} catch (error) {
  $("form-error").textContent = message(error);
}
