/** WebSocket client for the STRATOS dashboard server. */

import type { Frame } from "./frame";

const RECONNECT_MS = 5000;

/**
 * Same host as the page. "?run=ID&controller=NAME&seed=N" in the page address
 * opens a stored run; add "&audit=1" to see the hidden truth as well.
 */
export function socketUrl(): string {
  const base = `${window.location.protocol === "https:" ? "wss" : "ws"}://${window.location.host}/ws`;
  const query = new URLSearchParams(window.location.search);
  const parts = [query.get("run"), query.get("controller"), query.get("seed")];
  if (!parts[0]) return base;
  const audit = query.get("audit") === "1" ? "?audit=1" : "";
  return `${base}/replay/${parts.map((p) => encodeURIComponent(p ?? "")).join("/")}${audit}`;
}

export class WebSocketClient {
  private ws: WebSocket | null = null;
  private replay = false;
  private onFrame: (frame: Frame) => void = () => {};
  private onStatus: (connected: boolean) => void = () => {};

  constructor(private url: string = socketUrl()) {
    this.connect();
  }

  private connect(): void {
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => this.onStatus(true);
    ws.onmessage = (event) => {
      const frame = JSON.parse(event.data) as Frame;
      if (frame.error) {
        this.showError(frame.error);
        return;
      }
      this.replay = frame.mode === "replay";
      this.onFrame(frame);
    };
    ws.onclose = () => {
      this.onStatus(false);
      setTimeout(() => this.connect(), RECONNECT_MS);
    };
  }

  private showError(text: string): void {
    console.warn(text);
    const badge = document.getElementById("mode-badge");
    if (badge) badge.textContent = text;
  }

  /** Commands that only change the view: pause, resume, set_speed, seek. */
  public send(command: { action: string; [key: string]: unknown }): void {
    if (this.isConnected()) this.ws!.send(JSON.stringify(command));
  }

  /** Commands that change the simulation. The server refuses them for a stored run too. */
  public sendSandbox(command: { action: string; [key: string]: unknown }): void {
    if (!this.replay) this.send(command);
  }

  public onMessage(handler: (frame: Frame) => void): void {
    this.onFrame = handler;
  }

  public onConnection(handler: (connected: boolean) => void): void {
    this.onStatus = handler;
  }

  public isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }
}
