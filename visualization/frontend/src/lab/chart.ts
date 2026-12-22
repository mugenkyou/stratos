/** A small SVG line chart with a shared step cursor. */

export interface Series { name: string; values: (number | null)[]; color: string }
export interface Mark { step: number; label: string }

const NS = "http://www.w3.org/2000/svg";
const W = 520, H = 170, LEFT = 34, RIGHT = 10, TOP = 14, BOTTOM = 20;

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, text = "", className = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function svg(tag: string, attributes: Record<string, string | number>, parent?: Element): SVGElement {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, String(v));
  parent?.append(node);
  return node;
}

export const number = (v: number | null | undefined, digits = 3): string =>
  v === null || v === undefined || !Number.isFinite(v) ? "n/a" : v.toFixed(digits);

/** Frame shared by the charts: x scale, cursor, hover and tooltip. */
abstract class StepChart {
  readonly node = el("div", "", "chart");
  protected readonly plot: SVGElement;
  protected readonly value = el("span");
  private readonly cursor: SVGElement;
  private readonly tip = el("div", "", "tip");

  constructor(title: string, protected readonly last: number, protected readonly height: number,
              protected readonly width: number, protected readonly left: number,
              onPick: (step: number) => void) {
    const head = el("header");
    head.append(el("h3", title), this.value);
    this.plot = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title });
    this.cursor = svg("line", { class: "cursor", y1: TOP - 6, y2: height - BOTTOM });
    this.tip.hidden = true;
    this.node.append(head, this.plot, this.tip);
    const pick = (event: PointerEvent) => {
      const box = this.plot.getBoundingClientRect();
      const x = ((event.clientX - box.left) / box.width) * width;
      return Math.min(last, Math.max(0, Math.round(((x - left) / (width - left - RIGHT)) * last)));
    };
    this.plot.addEventListener("pointermove", (event) => {
      const step = pick(event as PointerEvent);
      this.tip.replaceChildren(el("div", `Step ${step}`), ...this.describe(step));
      this.tip.hidden = false;
      const box = this.node.getBoundingClientRect();
      const x = (event as PointerEvent).clientX - box.left;
      this.tip.style.left = `${x + 14 + this.tip.offsetWidth > box.width ? x - this.tip.offsetWidth - 14 : x + 14}px`;
      this.tip.style.top = "32px";
    });
    this.plot.addEventListener("pointerleave", () => (this.tip.hidden = true));
    this.plot.addEventListener("click", (event) => onPick(pick(event as PointerEvent)));
  }

  protected x(step: number): number {
    return this.left + (step / Math.max(1, this.last)) * (this.width - this.left - RIGHT);
  }

  protected axis(): void {
    const marks = 5;
    for (let i = 0; i <= marks; i++) {
      const step = Math.round((i / marks) * this.last);
      const text = svg("text", {
        x: this.x(step), y: this.height - 5, "text-anchor": i === 0 ? "start" : i === marks ? "end" : "middle",
      }, this.plot);
      text.textContent = String(step);
    }
  }

  protected faults(marks: Mark[]): void {
    for (const mark of marks) {
      const x = this.x(mark.step);
      const triangle = svg("path", { class: "fault", d: `M${x - 4} 1h8l-4 7z` }, this.plot);
      svg("title", {}, triangle).textContent = `${mark.label} at step ${mark.step}`;
    }
  }

  protected finish(): void {
    this.plot.append(this.cursor);
    this.at(0);
  }

  at(step: number): void {
    this.cursor.setAttribute("x1", String(this.x(step)));
    this.cursor.setAttribute("x2", String(this.x(step)));
    this.value.textContent = this.summary(step);
  }

  protected abstract summary(step: number): string;
  protected abstract describe(step: number): HTMLElement[];

  protected row(name: string, value: string, color: string): HTMLElement {
    const row = el("div");
    const key = el("i", "", "key");
    key.style.background = color;
    row.append(key, " ", el("b", value), el("span", name));
    return row;
  }
}

export class LineChart extends StepChart {
  constructor(title: string, private readonly series: Series[], last: number, marks: Mark[],
              onPick: (step: number) => void) {
    super(title, last, H, W, LEFT, onPick);
    const all = series.flatMap((s) => s.values).filter((v): v is number => v !== null);
    let low = Math.min(...all), high = Math.max(...all);
    if (!all.length) [low, high] = [0, 1];
    if (high - low < 0.05) [low, high] = [low - 0.025, high + 0.025];
    const y = (v: number) => TOP + (1 - (v - low) / (high - low)) * (H - TOP - BOTTOM);
    for (let i = 0; i <= 3; i++) {
      const v = low + ((high - low) * i) / 3;
      svg("line", { x1: LEFT, x2: W - RIGHT, y1: y(v), y2: y(v), stroke: "var(--grid)" }, this.plot);
      const text = svg("text", { x: LEFT - 5, y: y(v) + 4, "text-anchor": "end" }, this.plot);
      text.textContent = v.toFixed(2);
    }
    this.axis();
    series.forEach((s, index) => {
      const d = s.values.map((v, i) => (v === null ? "" : `${i ? "L" : "M"}${this.x(i).toFixed(1)} ${y(v).toFixed(1)}`));
      svg("path", { d: d.join(""), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round",
        // The second line is dashed, so equal lines stay visible.
        ...(index ? { "stroke-dasharray": "6 5" } : {}) }, this.plot);
    });
    this.faults(marks);
    this.finish();
  }

  protected summary(step: number): string {
    return this.series.map((s) => `${s.name} ${number(s.values[step])}`).join("   ");
  }

  protected describe(step: number): HTMLElement[] {
    return this.series.map((s) => this.row(s.name, step < s.values.length ? number(s.values[step]) : "ended", s.color));
  }
}

/** One lane per strategy and action that was used, a tick for every step it was sent. */
export class ActionChart extends StepChart {
  constructor(private readonly series: { name: string; actions: (string | null)[]; color: string }[],
              last: number, marks: Mark[], onPick: (step: number) => void) {
    const lanes = [...new Set(series.flatMap((s) => s.actions))].filter(
      (a): a is string => a !== null && a !== "no_action");
    lanes.sort();
    super("Actions (steps without an action are left empty)", last, TOP + BOTTOM + Math.max(1, lanes.length) * 24, 1060, 116, onPick);
    this.node.classList.add("wide");
    if (!lanes.length) {
      svg("text", { x: 116, y: TOP + 14 }, this.plot).textContent = "Neither strategy sent an action.";
    }
    lanes.forEach((lane, i) => {
      const top = TOP + i * 24;
      const text = svg("text", { x: 108, y: top + 14, "text-anchor": "end" }, this.plot);
      text.textContent = lane;
      svg("line", { x1: 116, x2: 1050, y1: top + 22, y2: top + 22, stroke: "var(--grid)" }, this.plot);
      series.forEach((s, j) => {
        const d = s.actions.map((a, t) => (a === lane ? `M${this.x(t).toFixed(1)} ${top + 1 + j * 11}v8` : ""));
        svg("path", { d: d.join(""), stroke: s.color, "stroke-width": 2.5, fill: "none" }, this.plot);
      });
    });
    this.axis();
    this.faults(marks);
    this.finish();
  }

  protected summary(step: number): string {
    return this.series.map((s) => `${s.name}: ${s.actions[step] ?? "ended"}`).join("   ");
  }

  protected describe(step: number): HTMLElement[] {
    return this.series.map((s) => this.row(s.name, s.actions[step] ?? "ended", s.color));
  }
}
