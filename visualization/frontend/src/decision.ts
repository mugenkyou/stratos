import { WebSocketClient } from "./connection/WebSocketClient";
import { applyMode, type Frame } from "./connection/frame";
import { trendArrow } from "./utils/trends";

const fmt = (n: number) => n.toFixed(2);

function toneClass(frame: Frame): string {
  if (frame.terminated) return "tone-red";
  if (frame.action === "diagnose") return "tone-blue";
  if (frame.action_id) return "tone-green";
  return "tone-gray";
}

function render(frame: Frame): void {
  const el = (id: string) => document.getElementById(id)!;
  const action = frame.action_name ?? "—";
  const t = frame.telemetry;
  applyMode(frame);
  el("decision-root").className = toneClass(frame);
  el("el-header").textContent = `STEP ${frame.step}  [${action}]  ${frame.controller} (${frame.track})`;
  el("el-obs").textContent = [
    ["cpu_temp", t.cpu_temperature],
    ["power_temp", t.power_temperature],
    ["battery", t.battery_soc],
    ["voltage", t.voltage],
    ["current", t.current_draw],
    ["memory", t.memory_integrity],
  ]
    .map(([name, value]) => `${name} ${fmt(value as number)} ${trendArrow(name as string, value as number)}`)
    .join("\n");
  const u = frame.uncertainty;
  const confidence = typeof u?.confidence === "number" ? fmt(u.confidence) : u?.confidence;
  el("el-unc").textContent = u ? `${u.fault ?? "unknown"}, confidence ${confidence ?? "not given"}` : "not reported";
  el("el-action").textContent = action;
  el("el-reason").textContent = frame.end_reason || frame.reason || "—";
}

const ws = new WebSocketClient();
const conn = document.getElementById("conn");
ws.onConnection((connected) => {
  if (!conn) return;
  conn.textContent = connected ? "Live" : "Disconnected";
  conn.classList.toggle("live", connected);
});
ws.onMessage(render);
