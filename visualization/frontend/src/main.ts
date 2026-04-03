/**
 * STRATOS Earth-Satellite 3D Visualization
 * Main entry point
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { createEarth, updateEarth } from './earth/Earth';
import { createSatellite, updateSatellite, SatelliteState } from './satellite/Satellite';
import { WebSocketClient } from './connection/WebSocketClient';
import { updateTelemetryUI, updateFaultUI, addActionLog, updateStatsUI } from './ui/TelemetryPanel';

// Scene setup
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 10000);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });

renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
document.getElementById('app')!.appendChild(renderer.domElement);

// Camera position
camera.position.set(0, 2, 5);

// Controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.05;
controls.minDistance = 2;
controls.maxDistance = 20;

// Lighting
const ambientLight = new THREE.AmbientLight(0x404040, 0.5);
scene.add(ambientLight);

const sunLight = new THREE.DirectionalLight(0xffffff, 2);
sunLight.position.set(5, 3, 5);
scene.add(sunLight);

// Stars background
const starsGeometry = new THREE.BufferGeometry();
const starPositions = new Float32Array(10000 * 3);
for (let i = 0; i < starPositions.length; i += 3) {
    const r = 500 + Math.random() * 500;
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    starPositions[i] = r * Math.sin(phi) * Math.cos(theta);
    starPositions[i + 1] = r * Math.sin(phi) * Math.sin(theta);
    starPositions[i + 2] = r * Math.cos(phi);
}
starsGeometry.setAttribute('position', new THREE.BufferAttribute(starPositions, 3));
const starsMaterial = new THREE.PointsMaterial({ color: 0xffffff, size: 0.5 });
const stars = new THREE.Points(starsGeometry, starsMaterial);
scene.add(stars);

// Create Earth and Satellite
const earth = createEarth();
scene.add(earth);

const satellite = createSatellite();
scene.add(satellite.group);

// Satellite state
let satelliteState: SatelliteState = {
    telemetry: {
        battery_soc: 0.8,
        cpu_temperature: 0.3,
        power_temperature: 0.25,
        cpu_load: 0.4,
        current_draw: 0.35,
        memory_integrity: 1.0,
        signal_stability: 0.9,
        voltage: 0.85
    },
    faults: {
        seu: false,
        latchup: false,
        thermal: false,
        memory: false,
        power: false
    },
    action: null,
    step: 0,
    episode: 1,
    totalReward: 0,
    faultsRecovered: 0
};

// Simulation state
let isPaused = false;
let simSpeed = 1;
let orbitAngle = 0;

// WebSocket connection
const wsClient = new WebSocketClient('ws://localhost:8000/ws');

wsClient.onMessage((data) => {
    // Debug: log all incoming data
    if (data.faults) {
        const activeFaults = Object.entries(data.faults).filter(([k, v]) => v).map(([k]) => k);
        if (activeFaults.length > 0) {
            console.log('🔴 Active faults:', activeFaults, data.faults);
        }
    }
    
    // Update satellite state from backend
    if (data.telemetry) {
        // Merge telemetry, keeping defaults for missing fields
        satelliteState.telemetry = {
            ...satelliteState.telemetry,
            ...data.telemetry,
            // Add signal_stability as derived from memory_integrity if not provided
            signal_stability: data.telemetry.signal_stability ?? data.telemetry.memory_integrity ?? 0.9,
        };
    }
    if (data.faults) {
        satelliteState.faults = data.faults;
    }
    if (data.action !== undefined) {
        satelliteState.action = data.action;
        // Only log non-trivial actions (skip NO_ACTION heuristic spam)
        const actionName = data.action_name || '';
        if (data.action !== 0 || actionName.includes('INJECTED')) {
            addActionLog(data.step, data.action_name || data.action, data.reason || '');
            // Track recoveries
            if (data.action > 0 && data.action <= 6) {
                satelliteState.faultsRecovered++;
            }
        }
    }
    if (data.step !== undefined) {
        satelliteState.step = data.step;
    }
    if (data.reward !== undefined) {
        satelliteState.totalReward += data.reward;
    }
    if (data.episode !== undefined) {
        satelliteState.episode = data.episode;
    }
    if (data.terminated && !data.truncated) {
        // Satellite failed - reset
        satelliteState.totalReward = 0;
        satelliteState.faultsRecovered = 0;
    }
    
    // Debug: log telemetry changes
    if (data.step && data.step % 50 === 0) {
        console.log(`[Step ${data.step}] Telemetry:`, data.telemetry, 'Faults:', data.faults);
    }
});

wsClient.onConnect(() => {
    console.log('Connected to STRATOS backend');
    hideLoading();
});

wsClient.onDisconnect(() => {
    console.log('Disconnected from backend - running in demo mode');
    hideLoading();
});

// Demo mode - simulate data if no backend
let demoInterval: number;
function startDemoMode() {
    demoInterval = setInterval(() => {
        if (isPaused) return;
        
        // Simulate telemetry changes
        satelliteState.telemetry.battery_soc = Math.max(0.1, satelliteState.telemetry.battery_soc - 0.001 * simSpeed);
        satelliteState.telemetry.cpu_temperature = 0.3 + Math.sin(Date.now() / 5000) * 0.1;
        satelliteState.telemetry.cpu_load = 0.4 + Math.random() * 0.1;
        
        // Randomly inject faults
        if (Math.random() < 0.01 * simSpeed) {
            const faultTypes = ['seu', 'latchup', 'thermal', 'memory', 'power'];
            const fault = faultTypes[Math.floor(Math.random() * faultTypes.length)] as keyof typeof satelliteState.faults;
            satelliteState.faults[fault] = true;
            setTimeout(() => { satelliteState.faults[fault] = false; }, 3000);
        }
        
        satelliteState.step++;
    }, 100) as unknown as number;
}

// Hide loading screen
function hideLoading() {
    const loading = document.getElementById('loading');
    if (loading) {
        loading.classList.add('hidden');
    }
    // Start demo mode if no backend
    setTimeout(() => {
        if (!wsClient.isConnected()) {
            startDemoMode();
        }
    }, 2000);
}

// UI Controls
document.getElementById('btn-pause')?.addEventListener('click', () => {
    isPaused = !isPaused;
    const btn = document.getElementById('btn-pause');
    if (btn) btn.textContent = isPaused ? '▶' : '⏸';
});

document.getElementById('btn-speed')?.addEventListener('click', () => {
    const speeds = [0.5, 1, 2, 4];
    const idx = speeds.indexOf(simSpeed);
    simSpeed = speeds[(idx + 1) % speeds.length];
    const btn = document.getElementById('btn-speed');
    if (btn) btn.textContent = simSpeed + 'x';
});

document.getElementById('btn-reset')?.addEventListener('click', () => {
    wsClient.send({ action: 'reset' });
    satelliteState.step = 0;
    satelliteState.totalReward = 0;
    satelliteState.episode++;
});

// Individual fault injection buttons
document.getElementById('btn-inject-seu')?.addEventListener('click', () => {
    wsClient.send({ action: 'inject_fault', fault_type: 'SEU' });
    console.log('🔵 Injecting SEU fault');
});

document.getElementById('btn-inject-latchup')?.addEventListener('click', () => {
    wsClient.send({ action: 'inject_fault', fault_type: 'LATCH_UP' });
    console.log('🔴 Injecting LATCH_UP fault');
});

document.getElementById('btn-inject-thermal')?.addEventListener('click', () => {
    wsClient.send({ action: 'inject_fault', fault_type: 'THERMAL' });
    console.log('🟠 Injecting THERMAL fault');
});

document.getElementById('btn-inject-memory')?.addEventListener('click', () => {
    wsClient.send({ action: 'inject_fault', fault_type: 'MEMORY' });
    console.log('🟢 Injecting MEMORY fault');
});

document.getElementById('btn-inject-power')?.addEventListener('click', () => {
    wsClient.send({ action: 'inject_fault', fault_type: 'POWER' });
    console.log('🟡 Injecting POWER fault');
});

// Animation loop
function animate() {
    requestAnimationFrame(animate);
    
    const delta = 0.016 * simSpeed;
    
    if (!isPaused) {
        // Update orbit
        orbitAngle += delta * 0.1;
        const orbitRadius = 2.5;
        satellite.group.position.x = Math.cos(orbitAngle) * orbitRadius;
        satellite.group.position.z = Math.sin(orbitAngle) * orbitRadius;
        satellite.group.position.y = Math.sin(orbitAngle * 0.5) * 0.3;
        
        // Face direction of travel
        satellite.group.lookAt(
            satellite.group.position.x - Math.sin(orbitAngle),
            0,
            satellite.group.position.z + Math.cos(orbitAngle)
        );
        
        // Update visuals
        updateEarth(earth, delta);
        updateSatellite(satellite, satelliteState, delta);
    }
    
    // Update UI
    updateTelemetryUI(satelliteState.telemetry);
    updateFaultUI(satelliteState.faults);
    updateStatsUI(satelliteState);
    
    controls.update();
    renderer.render(scene, camera);
}

// Handle resize
window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
});

// Start
animate();
hideLoading();

console.log('🛰️ STRATOS Earth-Satellite Simulation initialized');
