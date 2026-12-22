import { WebSocketClient } from "./connection/WebSocketClient";
import { applyMode, NO_FLAGS, type FlagKey as FaultKey, type Frame } from "./connection/frame";

type Telemetry = {
  voltage: number;
  current_draw: number;
  battery_soc: number;
  cpu_temperature: number;
  power_temperature: number;
  memory_integrity: number;
  cpu_load: number;
};

type Faults = Record<FaultKey, boolean>;

type LineSeries = {
  values: number[];
  color: string;
  width?: number;
};

type Threshold = {
  value: number;
  color: string;
};

type FaultProbabilities = {
  p_seu: number;
  p_latchup: number;
  p_thermal_runaway: number;
  p_memory_corrupt: number;
  p_power_fault: number;
};

const MAX_POINTS = 120;
const SERIES_SAMPLE_STEP = 2;
const CHART_RENDER_INTERVAL_MS = 120;
const FAULT_ORDER: FaultKey[] = [
  "seu",
  "latchup",
  "thermal",
  "memory",
  "power",
];
const history = {
  battery: [] as number[],
  voltage: [] as number[],
  current: [] as number[],
  cpuTemp: [] as number[],
  powerTemp: [] as number[],
  cpuLoad: [] as number[],
  memory: [] as number[],
  totalReward: [] as number[],
  radiation: [] as number[],
  faultCount: [] as number[],
  degradation: [] as number[],
  recovered: [] as number[],
  openFaults: [] as number[],
};

/** Verified by the server; null when the hidden truth is not shown. */
let recovered: number | null = 0;
let open: number | null = 0;
let recoverySteps: number[] = [];

let lastTelemetry: Telemetry | null = null;
let lastStep = 0;
let paused = false;
let spikeUntil = 0;
let activeProfile = "none";
let lastSeriesStep = -1;
let pendingChartRender = false;
let chartsDirty = false;
let lastChartRenderTs = 0;
let lastFaultProbabilities: FaultProbabilities = {
  p_seu: 0,
  p_latchup: 0,
  p_thermal_runaway: 0,
  p_memory_corrupt: 0,
  p_power_fault: 0,
};

const wsStatus = must("ws-status");
const statusStep = must("status-step");
const statusEpisode = must("status-episode");
const statusReward = must("status-reward");

const flowState = must("flow-state");
const flowAction = must("flow-action");
const flowReward = must("flow-reward");

const impactImmediate = must("impact-immediate");
const impactPropagation = must("impact-propagation");
const impactOpen = must("impact-open");
const actionExplain = must("action-explain");

const faultEvents = must("fault-events");

const envRadiation = must("env-radiation");
const envCorrelation = must("env-correlation");
const envDegradation = must("env-degradation");
const envProfile = must("env-profile");

const txtRecoveryRate = must("txt-recovery-rate");
const txtRecoveryTime = must("txt-recovery-time");
const txtRatio = must("txt-ratio");
const txtStability = must("txt-stability");

const barRecoveryRate = must("bar-recovery-rate");
const barRecoveryTime = must("bar-recovery-time");
const barRatio = must("bar-ratio");
const barStability = must("bar-stability");

const nodePower = must("node-power");
const nodeThermal = must("node-thermal");
const nodeCompute = must("node-compute");
const nodePowerText = must("node-power-text");
const nodeThermalText = must("node-thermal-text");
const nodeComputeText = must("node-compute-text");

const profileSelect = mustSel("profile-select") as HTMLSelectElement;
const btnReset = mustSel("btn-reset") as HTMLButtonElement;
const btnPause = mustSel("btn-pause") as HTMLButtonElement;

const faultTypeSelect = mustSel("fault-type") as HTMLSelectElement;
const faultIntensitySelect = mustSel("fault-intensity") as HTMLSelectElement;
const btnInject = mustSel("btn-inject") as HTMLButtonElement;
const btnRadiationSpike = mustSel("btn-radiation-spike") as HTMLButtonElement;

const chartPower = mustCanvas("chart-power");
const chartThermal = mustCanvas("chart-thermal");
const chartCompute = mustCanvas("chart-compute");
const chartRecovery = mustCanvas("chart-recovery");
const chartReward = mustCanvas("chart-reward");
const chartSuccess = mustCanvas("chart-success");
const chartRadiation = mustCanvas("chart-radiation");
const chartDegradation = mustCanvas("chart-degradation");
const chartCausal = mustCanvas("chart-causal");

const wsClient = new WebSocketClient();

wsClient.onConnection((connected) => {
  wsStatus.textContent = connected ? "ONLINE" : "RECONNECTING";
  wsStatus.style.color = connected ? "#23c5a8" : "#f6b64a";
});
wsClient.onMessage(handleMessage);

profileSelect.addEventListener("change", () => {
  activeProfile = profileSelect.value;
  wsClient.sendSandbox({ action: "set_profile", profile: profileSelect.value });
});

btnReset.addEventListener("click", () => {
  wsClient.sendSandbox({ action: "reset", profile: profileSelect.value });
});

btnPause.addEventListener("click", () => {
  paused = !paused;
  wsClient.send({ action: paused ? "pause" : "resume" });
  btnPause.textContent = paused ? "Resume" : "Pause";
});

btnInject.addEventListener("click", () => {
  wsClient.sendSandbox({
    action: "inject_fault",
    fault_type: faultTypeSelect.value,
    severity: Number(faultIntensitySelect.value),
  });
});

btnRadiationSpike.addEventListener("click", () => {
  if (spikeUntil > Date.now()) {
    return;
  }

  const previousProfile = activeProfile;
  spikeUntil = Date.now() + 9000;
  wsClient.sendSandbox({ action: "set_profile", profile: "storm" });

  window.setTimeout(() => {
    wsClient.sendSandbox({ action: "set_profile", profile: previousProfile });
  }, 9000);
});

function handleMessage(frame: Frame): void {
  applyMode(frame);
  if (frame.reset || (frame.mode === "replay" && frame.step === 0)) {
    Object.values(history).forEach((series) => (series.length = 0));
    recoverySteps = [];
    lastSeriesStep = -1;
    lastTelemetry = null;
  }
  const telemetry = frame.telemetry as Telemetry;
  const faults = frame.truth?.flags ?? NO_FLAGS;
  const actionName = frame.action_name ?? "NO_ACTION";
  lastStep = frame.step;
  activeProfile = frame.radiation_profile;
  profileSelect.value = activeProfile;
  recovered = frame.truth?.recovered ?? null;
  open = frame.truth?.open ?? null;

  statusStep.textContent = String(frame.step);
  statusEpisode.textContent = String(frame.episode);
  statusReward.textContent = frame.total_reward.toFixed(2);

  const radiation = frame.radiation_intensity;
  envProfile.textContent = activeProfile;
  envRadiation.textContent = radiation === null ? "-" : (radiation * 100).toFixed(1);

  const probs = frame.truth?.probabilities as FaultProbabilities | null | undefined;
  if (probs) {
    lastFaultProbabilities = probs;
    const expected = Object.values(probs).reduce((a, b) => a + b, 0);
    impactPropagation.textContent = `${expected.toFixed(3)} faults expected per step`;
  }

  const degradation = clamp01(
    0.35 * (1 - telemetry.memory_integrity) +
      0.25 * telemetry.cpu_temperature +
      0.25 * telemetry.power_temperature +
      0.15 * telemetry.current_draw,
  );
  const faultCount = FAULT_ORDER.filter((key) => faults[key]).length;

  if (frame.step !== lastSeriesStep && frame.step % SERIES_SAMPLE_STEP === 0) {
    push(history.battery, telemetry.battery_soc);
    push(history.voltage, telemetry.voltage);
    push(history.current, telemetry.current_draw);
    push(history.cpuTemp, telemetry.cpu_temperature);
    push(history.powerTemp, telemetry.power_temperature);
    push(history.cpuLoad, telemetry.cpu_load);
    push(history.memory, telemetry.memory_integrity);
    pushRaw(history.totalReward, frame.total_reward);
    push(history.radiation, radiation ?? 0);
    push(history.faultCount, faultCount / FAULT_ORDER.length);
    push(history.degradation, degradation);
    pushRaw(history.recovered, recovered ?? 0);
    pushRaw(history.openFaults, open ?? 0);
    lastSeriesStep = frame.step;
    chartsDirty = true;
  }

  for (const f of frame.truth?.new_faults ?? []) {
    addFaultEvent(`Fault: ${f.fault}, severity ${f.severity}`, "critical-text");
  }
  for (const f of frame.truth?.recoveries ?? []) {
    recoverySteps.push(f.steps_to_recovery);
    addFaultEvent(`Verified recovery: ${f.fault} after ${f.steps_to_recovery} steps`, "");
  }
  if (frame.action_id) addFaultEvent(`Action: ${actionName}`, "");
  if (frame.end_reason) addFaultEvent(`Episode ended: ${frame.end_reason}`, "critical-text");

  flowState.textContent = resolveDominantIssue(telemetry);
  flowAction.textContent = actionName;
  flowReward.textContent = frame.reward.toFixed(3);
  actionExplain.textContent = `${frame.controller}: ${frame.reason || "no reason given"}`;

  updateImpact(telemetry);
  updateSubsystemMap(telemetry, faults);
  updateAnalytics(degradation);
  updateEnvironmentMetrics();
  scheduleChartRender();
  lastTelemetry = telemetry;
}

function scheduleChartRender(): void {
  if (!chartsDirty || pendingChartRender) {
    return;
  }

  pendingChartRender = true;
  window.requestAnimationFrame((ts) => {
    pendingChartRender = false;
    if (!chartsDirty) {
      return;
    }

    if (ts - lastChartRenderTs < CHART_RENDER_INTERVAL_MS) {
      scheduleChartRender();
      return;
    }

    lastChartRenderTs = ts;
    chartsDirty = false;
    renderAllCharts();
  });
}

function updateImpact(telemetry: Telemetry): void {
  impactOpen.textContent = open === null ? "hidden" : String(open);
  if (!lastTelemetry) {
    impactImmediate.textContent = "Awaiting baseline";
    return;
  }
  const tempDelta = telemetry.cpu_temperature - lastTelemetry.cpu_temperature;
  const powerDelta = telemetry.voltage - lastTelemetry.voltage;
  impactImmediate.textContent = `dT ${signed(tempDelta)} | dV ${signed(powerDelta)}`;
}

function updateSubsystemMap(
  telemetry: Telemetry,
  faults: Faults,
): void {
  const powerSeverity = Math.max(
    1 - telemetry.voltage,
    telemetry.current_draw,
    faults.power ? 1 : 0,
  );
  const thermalSeverity = Math.max(
    telemetry.cpu_temperature,
    telemetry.power_temperature,
    faults.thermal ? 1 : 0,
  );
  const computeSeverity = Math.max(
    telemetry.cpu_load,
    1 - telemetry.memory_integrity,
    faults.memory || faults.seu ? 1 : 0,
  );

  applyNode(nodePower, severityClass(powerSeverity));
  applyNode(nodeThermal, severityClass(thermalSeverity));
  applyNode(nodeCompute, severityClass(computeSeverity));

  nodePowerText.textContent = `V ${telemetry.voltage.toFixed(2)} | I ${telemetry.current_draw.toFixed(2)} | ${faults.power ? "POWER FAULT" : "managed"}`;
  nodeThermalText.textContent = `CPU ${telemetry.cpu_temperature.toFixed(2)} | PWR ${telemetry.power_temperature.toFixed(2)} | ${faults.thermal ? "THERMAL FAULT" : "cooling"}`;
  nodeComputeText.textContent = `Load ${telemetry.cpu_load.toFixed(2)} | Mem ${telemetry.memory_integrity.toFixed(2)} | ${faults.memory || faults.seu ? "DATA AT RISK" : "coherent"}`;

}

function updateAnalytics(degradation: number): void {
  const known = recovered !== null && open !== null;
  const total = known ? recovered! + open! : 0;
  const rate = total ? (100 * recovered!) / total : 0;
  const steps = recoverySteps.length ? avg(recoverySteps) : 0;
  const health = 100 * (1 - degradation);

  txtRecoveryRate.textContent = known ? (total ? `${rate.toFixed(1)}%` : "no faults") : "hidden";
  txtRecoveryTime.textContent = recoverySteps.length ? `${steps.toFixed(1)} steps` : "-";
  txtRatio.textContent = known ? `${recovered}:${open}` : "hidden";
  txtStability.textContent = health.toFixed(0);

  setBar(barRecoveryRate, rate);
  setBar(barRecoveryTime, Math.min(100, steps), true);
  setBar(barRatio, rate);
  setBar(barStability, health);
}

function updateEnvironmentMetrics(): void {
  const faults = denormalize(history.faultCount);
  const radiation = denormalize(history.radiation);
  const degradation = denormalize(history.degradation);

  const corr = correlation(radiation, faults);
  const currentDegradation =
    degradation.length > 0 ? degradation[degradation.length - 1] : 0;

  envCorrelation.textContent = Number.isFinite(corr) ? corr.toFixed(2) : "0.00";
  envDegradation.textContent = currentDegradation.toFixed(2);
}

function renderAllCharts(): void {
  drawLineChart(
    chartPower,
    [
      { values: history.battery, color: "#4de1b2" },
      { values: history.voltage, color: "#58b8ff" },
      { values: history.current, color: "#ffd267" },
    ],
    [
      { value: 0.3, color: "rgba(255,100,110,0.45)" },
      { value: 0.6, color: "rgba(246,182,74,0.35)" },
    ],
  );

  drawLineChart(
    chartThermal,
    [
      { values: history.cpuTemp, color: "#ff8b74" },
      { values: history.powerTemp, color: "#f7c062" },
    ],
    [
      { value: 0.7, color: "rgba(246,182,74,0.35)" },
      { value: 0.9, color: "rgba(255,100,110,0.5)" },
    ],
  );

  drawLineChart(
    chartCompute,
    [
      { values: history.cpuLoad, color: "#8ec1ff" },
      { values: history.memory, color: "#3fe7c5" },
    ],
    [
      { value: 0.25, color: "rgba(255,100,110,0.45)" },
      { value: 0.5, color: "rgba(246,182,74,0.3)" },
    ],
  );

  const top = Math.max(1, ...history.recovered, ...history.openFaults);
  const scaled = (values: number[]) => values.map((v) => v / top);
  drawLineChart(chartRecovery, [
    { values: history.faultCount, color: "#ff646e" },
    { values: scaled(history.recovered), color: "#4de1b2" },
  ]);
  drawLineChart(chartReward, [
    {
      values: history.totalReward.map(scaleReward),
      color: "#f6b64a",
      width: 2.2,
    },
  ]);
  drawLineChart(chartSuccess, [
    { values: scaled(history.recovered), color: "#4de1b2" },
    { values: scaled(history.openFaults), color: "#ff646e" },
  ]);
  drawLineChart(chartRadiation, [
    { values: history.radiation, color: "#ffd267" },
    { values: history.faultCount, color: "#ff646e" },
  ]);
  drawLineChart(chartDegradation, [
    { values: history.degradation, color: "#ff9e71" },
  ]);
  drawCausalGraph(
    chartCausal,
    lastFaultProbabilities,
    flowAction.textContent || "NO_ACTION",
  );
}

function drawLineChart(
  canvas: HTMLCanvasElement,
  series: LineSeries[],
  thresholds: Threshold[] = [],
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return;
  }

  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (width <= 0 || height <= 0) {
    return;
  }

  const targetWidth = Math.floor(width * dpr);
  const targetHeight = Math.floor(height * dpr);
  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth;
    canvas.height = targetHeight;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.clearRect(0, 0, width, height);

  for (const thr of thresholds) {
    const y = (1 - thr.value) * height;
    ctx.strokeStyle = thr.color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  for (const line of series) {
    if (line.values.length < 2) {
      continue;
    }

    ctx.strokeStyle = line.color;
    ctx.lineWidth = line.width ?? 1.6;
    ctx.beginPath();

    const points = line.values;
    const len = points.length;
    for (let idx = 0; idx < len; idx += 1) {
      const x = (idx / Math.max(1, len - 1)) * width;
      const y = (1 - clamp01(points[idx])) * height;
      if (idx === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    }

    ctx.stroke();
  }
}

function drawCausalGraph(
  canvas: HTMLCanvasElement,
  probs: FaultProbabilities,
  actionName: string,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return;
  }

  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const targetWidth = Math.floor(width * dpr);
  const targetHeight = Math.floor(height * dpr);
  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth;
    canvas.height = targetHeight;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const pFaults = clamp01(
    probs.p_seu +
      probs.p_latchup +
      probs.p_thermal_runaway +
      probs.p_memory_corrupt +
      probs.p_power_fault,
  );
  const pThermal = clamp01(probs.p_thermal_runaway);

  const nodes = [
    { x: width * 0.12, y: height * 0.32, label: `Radiation ${activeProfile}` },
    {
      x: width * 0.38,
      y: height * 0.25,
      label: `Faults p=${pFaults.toFixed(2)}`,
    },
    {
      x: width * 0.38,
      y: height * 0.68,
      label: `Thermal p=${pThermal.toFixed(2)}`,
    },
    { x: width * 0.64, y: height * 0.42, label: "State" },
    {
      x: width * 0.86,
      y: height * 0.42,
      label: actionName.replaceAll("_", " "),
    },
  ];

  const links: [number, number][] = [
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 3],
    [3, 4],
  ];

  ctx.strokeStyle = "rgba(124, 186, 255, 0.5)";
  ctx.lineWidth = 1.2;
  for (const [from, to] of links) {
    ctx.beginPath();
    ctx.moveTo(nodes[from].x, nodes[from].y);
    ctx.lineTo(nodes[to].x, nodes[to].y);
    ctx.stroke();
  }

  nodes.forEach((node, idx) => {
    const intensity =
      idx === 1
        ? pFaults
        : idx === 2
          ? pThermal
          : idx === 4 && actionName !== "NO_ACTION"
            ? 1
            : 0.15;
    const fillAlpha = 0.15 + 0.45 * intensity;
    ctx.fillStyle = `rgba(13, 34, 56, ${fillAlpha.toFixed(3)})`;
    ctx.strokeStyle = "rgba(104, 166, 230, 0.8)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(node.x, node.y, 19, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#d4e8ff";
    ctx.font = "11px JetBrains Mono";
    ctx.textAlign = "center";
    ctx.fillText(node.label, node.x, node.y + 34);
  });
}

function resolveDominantIssue(telemetry: Telemetry): string {
  if (telemetry.memory_integrity < 0.3) {
    return "Memory Integrity Collapse";
  }
  if (telemetry.cpu_temperature > 0.85 || telemetry.power_temperature > 0.85) {
    return "Thermal Escalation";
  }
  if (telemetry.voltage < 0.32) {
    return "Power Instability";
  }
  if (telemetry.cpu_load > 0.8) {
    return "Compute Stress";
  }
  return "Nominal Trajectory";
}

function applyNode(
  el: HTMLElement,
  state: "normal" | "warn" | "critical",
): void {
  el.classList.remove("normal", "warn", "critical");
  el.classList.add(state);
}

function severityClass(value: number): "normal" | "warn" | "critical" {
  if (value > 0.85) {
    return "critical";
  }
  if (value > 0.6) {
    return "warn";
  }
  return "normal";
}

function setBar(el: HTMLElement, percent: number, inverse = false): void {
  const p = Math.max(0, Math.min(100, percent));
  el.style.width = `${p.toFixed(1)}%`;
  el.classList.remove("warn", "critical");

  const score = inverse ? 100 - p : p;
  if (score < 45) {
    el.classList.add("critical");
  } else if (score < 70) {
    el.classList.add("warn");
  }
}

function addFaultEvent(message: string, cls: string): void {
  const item = document.createElement("div");
  item.className = `fault-item ${cls}`.trim();
  const step = document.createElement("strong");
  step.textContent = `T+${lastStep}`;
  item.append(step, ` ${message}`);
  faultEvents.prepend(item);

  while (faultEvents.children.length > 18) {
    faultEvents.removeChild(faultEvents.lastElementChild as Node);
  }
}

function signed(value: number): string {
  const sign = value >= 0 ? "+" : "";
  return `${sign}${value.toFixed(3)}`;
}

function scaleReward(value: number): number {
  const rewards = history.totalReward;
  const min = Math.min(0, ...rewards);
  const max = Math.max(1, ...rewards);
  return (value - min) / Math.max(1e-6, max - min);
}

function denormalize(values: number[]): number[] {
  return values.map((value) => clamp01(value));
}

function correlation(xs: number[], ys: number[]): number {
  if (xs.length < 2 || ys.length < 2 || xs.length !== ys.length) {
    return 0;
  }
  const avgX = avg(xs);
  const avgY = avg(ys);
  let top = 0;
  let bottomX = 0;
  let bottomY = 0;
  for (let idx = 0; idx < xs.length; idx += 1) {
    const dx = xs[idx] - avgX;
    const dy = ys[idx] - avgY;
    top += dx * dy;
    bottomX += dx * dx;
    bottomY += dy * dy;
  }
  const denom = Math.sqrt(bottomX * bottomY);
  if (denom < 1e-8) {
    return 0;
  }
  return top / denom;
}

function avg(values: number[]): number {
  if (values.length === 0) {
    return 0;
  }
  return values.reduce((acc, value) => acc + value, 0) / values.length;
}

function push(buffer: number[], value: number): void {
  pushRaw(buffer, clamp01(value));
}

function pushRaw(buffer: number[], value: number): void {
  buffer.push(value);
  if (buffer.length > MAX_POINTS) {
    buffer.shift();
  }
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
}

function must(id: string): HTMLElement {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing element: ${id}`);
  }
  return el;
}

function mustSel(selector: string): Element {
  const el = document.getElementById(selector);
  if (!el) {
    throw new Error(`Missing element: ${selector}`);
  }
  return el;
}

function mustCanvas(id: string): HTMLCanvasElement {
  const el = document.getElementById(id);
  if (!el || !(el instanceof HTMLCanvasElement)) {
    throw new Error(`Missing canvas: ${id}`);
  }
  return el;
}

window.addEventListener("resize", () => {
  chartsDirty = true;
  scheduleChartRender();
});
