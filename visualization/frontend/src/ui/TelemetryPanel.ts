/**
 * Telemetry UI updates
 */

import { SatelliteState } from '../satellite/Satellite';

const TELEMETRY_CONFIG = [
    { key: 'battery_soc', label: 'Battery SOC', unit: '%', mult: 100 },
    { key: 'cpu_temperature', label: 'CPU Temperature', unit: '°C', mult: 100, warn: 0.7, danger: 0.85 },
    { key: 'power_temperature', label: 'Power Temperature', unit: '°C', mult: 100, warn: 0.7, danger: 0.85 },
    { key: 'cpu_load', label: 'CPU Load', unit: '%', mult: 100, warn: 0.8, danger: 0.95 },
    { key: 'current_draw', label: 'Current Draw', unit: 'A', mult: 10 },
    { key: 'memory_integrity', label: 'Memory Integrity', unit: '%', mult: 100, warn: 0.5, danger: 0.3 },
    { key: 'signal_stability', label: 'Signal Stability', unit: '%', mult: 100, warn: 0.5, danger: 0.3 },
    { key: 'voltage', label: 'Voltage', unit: 'V', mult: 28 },
];

let initialized = false;

function initTelemetryRows() {
    const container = document.getElementById('telemetry-rows');
    if (!container || initialized) return;
    
    TELEMETRY_CONFIG.forEach(config => {
        const row = document.createElement('div');
        row.className = 'telemetry-row';
        row.innerHTML = `
            <span class="telemetry-label">${config.label}</span>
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
            barEl.style.width = `${value * 100}%`;
            barEl.className = 'telemetry-bar-fill';
            
            if (config.danger !== undefined && config.warn !== undefined) {
                if (config.key.includes('integrity') || config.key.includes('stability') || config.key.includes('battery')) {
                    // Lower is worse
                    if (value < config.danger) barEl.classList.add('danger');
                    else if (value < config.warn) barEl.classList.add('warning');
                } else {
                    // Higher is worse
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

const ACTION_NAMES: Record<number, string> = {
    [-1]: '⚡ FAULT INJECTED',
    0: 'NO_ACTION',
    1: '🔧 SUBSYSTEM_RESET',
    2: '💾 MEMORY_SCRUB',
    3: '⚡ LOAD_SHEDDING',
    4: '🔄 POWER_CYCLE',
    5: '❄️ THERMAL_THROTTLING',
    6: '🔒 ISOLATE_SUBSYSTEM',
};

let actionLogEntries: HTMLElement[] = [];
const MAX_LOG_ENTRIES = 15;

export function addActionLog(step: number, action: string | number, reason: string): void {
    const logContainer = document.getElementById('action-log');
    if (!logContainer) return;
    
    // Get action name
    let actionName: string;
    if (typeof action === 'number') {
        actionName = ACTION_NAMES[action] || `ACTION_${action}`;
    } else {
        actionName = action;
    }
    
    // Skip NO_ACTION entries to reduce clutter (unless reason is interesting)
    if (actionName === 'NO_ACTION' && reason === 'heuristic') {
        return;  // Skip boring entries
    }
    
    // Determine color based on action type
    let entryClass = 'action-entry';
    if (action === -1 || actionName.includes('INJECTED')) {
        entryClass += ' fault-inject';
    } else if (action !== 0 && action !== 'NO_ACTION') {
        entryClass += ' recovery-action';
    }
    
    const entry = document.createElement('div');
    entry.className = entryClass;
    entry.innerHTML = `
        <span class="step">[${step}]</span>
        <span class="action">${actionName}</span>
        <span class="reason">${reason}</span>
    `;
    
    logContainer.insertBefore(entry, logContainer.firstChild);
    actionLogEntries.unshift(entry);
    
    // Remove old entries
    while (actionLogEntries.length > MAX_LOG_ENTRIES) {
        const old = actionLogEntries.pop();
        if (old) logContainer.removeChild(old);
    }
}

export function updateStatsUI(state: SatelliteState): void {
    const stepEl = document.getElementById('stat-step');
    const episodeEl = document.getElementById('stat-episode');
    const rewardEl = document.getElementById('stat-reward');
    const recoveredEl = document.getElementById('stat-recovered');
    
    if (stepEl) stepEl.textContent = state.step.toString();
    if (episodeEl) episodeEl.textContent = state.episode.toString();
    if (rewardEl) rewardEl.textContent = state.totalReward.toFixed(2);
    if (recoveredEl) recoveredEl.textContent = state.faultsRecovered.toString();
}
