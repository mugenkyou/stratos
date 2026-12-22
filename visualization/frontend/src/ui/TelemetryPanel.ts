/**
 * Telemetry UI updates
 * Shows the first seven obs_v1 fields. They are normalised to 0..1 and shown
 * as a percentage of range, because the simulator defines no physical units.
 */

import { SatelliteState } from '../satellite/Satellite';

const TELEMETRY_CONFIG = [
    { key: 'battery_soc', label: 'Battery SOC', unit: '%', mult: 100, warn: 0.3, danger: 0.15, icon: '🔋' },
    { key: 'voltage', label: 'Voltage', unit: '%', mult: 100, warn: 0.7, danger: 0.5, icon: '⚡' },
    { key: 'current_draw', label: 'Current Draw', unit: '%', mult: 100, warn: 0.8, danger: 0.95, icon: '📊' },
    { key: 'cpu_temperature', label: 'CPU Temp', unit: '%', mult: 100, warn: 0.7, danger: 0.85, icon: '🌡️' },
    { key: 'power_temperature', label: 'Power Temp', unit: '%', mult: 100, warn: 0.7, danger: 0.85, icon: '🔥' },
    { key: 'cpu_load', label: 'CPU Load', unit: '%', mult: 100, warn: 0.8, danger: 0.95, icon: '💻' },
    { key: 'memory_integrity', label: 'Memory Integrity', unit: '%', mult: 100, warn: 0.5, danger: 0.15, icon: '💾' },
];

let initialized = false;

function initTelemetryRows() {
    const container = document.getElementById('telemetry-rows');
    if (!container || initialized) return;
    
    TELEMETRY_CONFIG.forEach(config => {
        const row = document.createElement('div');
        row.className = 'telemetry-row';
        row.innerHTML = `
            <span class="telemetry-label">${config.icon} ${config.label}</span>
            <span class="telemetry-value" id="val-${config.key}">--</span>
            <div class="telemetry-bar">
                <div class="telemetry-bar-fill" id="bar-${config.key}"></div>
            </div>
        `;
        container.appendChild(row);
    });
    
    initialized = true;
}

export function updateTelemetryUI(telemetry: Record<string, number>): void {
    initTelemetryRows();
    
    TELEMETRY_CONFIG.forEach(config => {
        const value = telemetry[config.key] ?? 0;
        const displayValue = (value * config.mult).toFixed(1);
        
        const valEl = document.getElementById(`val-${config.key}`);
        const barEl = document.getElementById(`bar-${config.key}`);
        
        if (valEl) {
            valEl.textContent = `${displayValue}${config.unit}`;
        }
        
        if (barEl) {
            barEl.style.width = `${Math.min(value * 100, 100)}%`;
            barEl.className = 'telemetry-bar-fill';
            
            // Apply warning/danger classes based on thresholds
            if (config.danger !== undefined && config.warn !== undefined) {
                // Check if this is a "lower is worse" metric
                const lowerIsWorse = config.key.includes('integrity') || 
                                     config.key.includes('battery') || 
                                     config.key.includes('voltage');
                
                if (lowerIsWorse) {
                    // Lower value = more danger (battery, memory, voltage)
                    if (value < config.danger) barEl.classList.add('danger');
                    else if (value < config.warn) barEl.classList.add('warning');
                } else {
                    // Higher value = more danger (temp, load, current)
                    if (value > config.danger) barEl.classList.add('danger');
                    else if (value > config.warn) barEl.classList.add('warning');
                }
            }
        }
    });
}

export function updateFaultUI(faults: Record<string, boolean>): void {
    const faultMap: Record<string, string> = {
        seu: 'fault-seu',
        latchup: 'fault-latchup',
        thermal: 'fault-thermal',
        memory: 'fault-memory',
        power: 'fault-power',
    };
    
    Object.entries(faultMap).forEach(([key, id]) => {
        const el = document.getElementById(id);
        if (el) {
            if (faults[key]) {
                el.classList.add('active');
            } else {
                el.classList.remove('active');
            }
        }
    });
}

const MAX_LOG_ENTRIES = 15;
const LOG_CLASS = { fault: 'fault-inject', action: 'recovery-action', recovered: 'verified-recovery' };

export function addActionLog(step: number, title: string, detail: string, kind: keyof typeof LOG_CLASS): void {
    const log = document.getElementById('action-log');
    if (!log) return;
    const entry = document.createElement('div');
    entry.className = `action-entry ${LOG_CLASS[kind]}`;
    // textContent, not innerHTML: a model's reason is untrusted text
    for (const [name, text] of [['step', `[${step}]`], ['action', title], ['reason', detail]]) {
        const span = document.createElement('span');
        span.className = name;
        span.textContent = text;
        entry.append(span, ' ');
    }
    log.prepend(entry);
    while (log.children.length > MAX_LOG_ENTRIES) log.lastElementChild!.remove();
}

export function updateStatsUI(state: SatelliteState): void {
    const stepEl = document.getElementById('stat-step');
    const episodeEl = document.getElementById('stat-episode');
    const rewardEl = document.getElementById('stat-reward');
    const recoveredEl = document.getElementById('stat-recovered');
    
    if (stepEl) stepEl.textContent = state.step.toString();
    if (episodeEl) episodeEl.textContent = state.episode.toString();
    if (rewardEl) rewardEl.textContent = state.totalReward.toFixed(2);
    if (recoveredEl) recoveredEl.textContent = state.faultsRecovered === null ? 'hidden' : state.faultsRecovered.toString();
}
