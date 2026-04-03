"""
STRATOS Earth-Satellite 3D Visualization - Complete Setup Script
=================================================================
This script creates ALL files and directories for the visualization.

Usage:
    python setup_visualization.py
    
Then:
    cd visualization/frontend && npm install && npm run dev
    (In another terminal) cd visualization/backend && python server.py
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).parent
VIZ_DIR = BASE_DIR / "visualization"

# =============================================================================
# DIRECTORY STRUCTURE
# =============================================================================

DIRECTORIES = [
    "visualization/frontend/src/earth/shaders",
    "visualization/frontend/src/satellite",
    "visualization/frontend/src/ui",
    "visualization/frontend/src/connection",
    "visualization/frontend/public/textures",
    "visualization/backend",
]

# =============================================================================
# FRONTEND FILES
# =============================================================================

PACKAGE_JSON = '''{
  "name": "stratos-earth-simulation",
  "version": "1.0.0",
  "description": "3D Earth Satellite Simulation with Causal RL Fault Recovery",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "three": "^0.160.0"
  },
  "devDependencies": {
    "@types/three": "^0.160.0",
    "typescript": "^5.3.3",
    "vite": "^5.0.10"
  }
}
'''

VITE_CONFIG = '''import { defineConfig } from 'vite'

export default defineConfig({
  root: '.',
  publicDir: 'public',
  server: {
    port: 5173,
    open: true
  },
  build: {
    outDir: 'dist'
  }
})
'''

TSCONFIG = '''{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "module": "ESNext",
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "noEmit": true,
    "strict": true,
    "noUnusedLocals": true,
    "noUnusedParameters": true,
    "noFallthroughCasesInSwitch": true
  },
  "include": ["src"]
}
'''

INDEX_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>STRATOS - Earth Satellite Simulation</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body { 
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: #000;
      overflow: hidden;
    }
    #app { width: 100vw; height: 100vh; }
    
    /* Telemetry Panel */
    #telemetry-panel {
      position: fixed;
      top: 20px;
      left: 20px;
      background: rgba(0, 20, 40, 0.85);
      border: 1px solid rgba(0, 150, 255, 0.3);
      border-radius: 12px;
      padding: 20px;
      color: #fff;
      min-width: 320px;
      backdrop-filter: blur(10px);
      z-index: 1000;
    }
    
    #telemetry-panel h2 {
      font-size: 14px;
      color: #0af;
      margin-bottom: 15px;
      text-transform: uppercase;
      letter-spacing: 2px;
    }
    
    .telemetry-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
      font-size: 12px;
    }
    
    .telemetry-label {
      color: #8cf;
      flex: 1;
    }
    
    .telemetry-value {
      color: #fff;
      font-family: 'Consolas', monospace;
      width: 60px;
      text-align: right;
    }
    
    .telemetry-bar {
      width: 100px;
      height: 6px;
      background: rgba(255,255,255,0.1);
      border-radius: 3px;
      margin-left: 10px;
      overflow: hidden;
    }
    
    .telemetry-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #0af, #0fa);
      border-radius: 3px;
      transition: width 0.3s ease;
    }
    
    .telemetry-bar-fill.warning { background: linear-gradient(90deg, #fa0, #f80); }
    .telemetry-bar-fill.danger { background: linear-gradient(90deg, #f00, #f40); }
    
    /* Fault Indicators */
    #fault-panel {
      position: fixed;
      top: 20px;
      right: 20px;
      background: rgba(40, 0, 0, 0.85);
      border: 1px solid rgba(255, 50, 50, 0.3);
      border-radius: 12px;
      padding: 20px;
      color: #fff;
      min-width: 200px;
      backdrop-filter: blur(10px);
      z-index: 1000;
    }
    
    #fault-panel h2 {
      font-size: 14px;
      color: #f55;
      margin-bottom: 15px;
      text-transform: uppercase;
      letter-spacing: 2px;
    }
    
    .fault-indicator {
      display: flex;
      align-items: center;
      margin-bottom: 8px;
      font-size: 12px;
    }
    
    .fault-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      margin-right: 10px;
      background: #333;
      transition: all 0.2s ease;
    }
    
    .fault-dot.active {
      background: #f00;
      box-shadow: 0 0 10px #f00, 0 0 20px #f00;
      animation: pulse 0.5s infinite alternate;
    }
    
    @keyframes pulse {
      from { opacity: 1; transform: scale(1); }
      to { opacity: 0.7; transform: scale(1.2); }
    }
    
    /* Action Log */
    #action-panel {
      position: fixed;
      bottom: 20px;
      left: 20px;
      background: rgba(0, 40, 20, 0.85);
      border: 1px solid rgba(0, 255, 100, 0.3);
      border-radius: 12px;
      padding: 20px;
      color: #fff;
      width: 400px;
      max-height: 200px;
      backdrop-filter: blur(10px);
      z-index: 1000;
    }
    
    #action-panel h2 {
      font-size: 14px;
      color: #0f8;
      margin-bottom: 15px;
      text-transform: uppercase;
      letter-spacing: 2px;
    }
    
    #action-log {
      font-family: 'Consolas', monospace;
      font-size: 11px;
      max-height: 120px;
      overflow-y: auto;
    }
    
    .action-entry {
      margin-bottom: 5px;
      padding: 5px;
      background: rgba(0,255,100,0.1);
      border-radius: 4px;
    }
    
    .action-entry .step { color: #888; }
    .action-entry .action { color: #0f8; font-weight: bold; }
    .action-entry .reason { color: #8f8; }
    
    /* Stats Panel */
    #stats-panel {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: rgba(20, 0, 40, 0.85);
      border: 1px solid rgba(150, 0, 255, 0.3);
      border-radius: 12px;
      padding: 20px;
      color: #fff;
      min-width: 200px;
      backdrop-filter: blur(10px);
      z-index: 1000;
    }
    
    #stats-panel h2 {
      font-size: 14px;
      color: #a0f;
      margin-bottom: 15px;
      text-transform: uppercase;
      letter-spacing: 2px;
    }
    
    .stat-row {
      display: flex;
      justify-content: space-between;
      margin-bottom: 8px;
      font-size: 14px;
    }
    
    .stat-value {
      font-family: 'Consolas', monospace;
      color: #fff;
      font-weight: bold;
    }
    
    /* Controls */
    #controls {
      position: fixed;
      top: 50%;
      right: 20px;
      transform: translateY(-50%);
      display: flex;
      flex-direction: column;
      gap: 10px;
      z-index: 1000;
    }
    
    .control-btn {
      width: 50px;
      height: 50px;
      border-radius: 50%;
      border: 2px solid rgba(255,255,255,0.3);
      background: rgba(0,0,0,0.5);
      color: #fff;
      font-size: 20px;
      cursor: pointer;
      transition: all 0.2s ease;
      backdrop-filter: blur(5px);
    }
    
    .control-btn:hover {
      background: rgba(0,150,255,0.3);
      border-color: #0af;
    }
    
    /* Loading */
    #loading {
      position: fixed;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      background: #000;
      display: flex;
      flex-direction: column;
      justify-content: center;
      align-items: center;
      z-index: 9999;
      transition: opacity 0.5s ease;
    }
    
    #loading.hidden {
      opacity: 0;
      pointer-events: none;
    }
    
    .loading-spinner {
      width: 60px;
      height: 60px;
      border: 3px solid #0af;
      border-top-color: transparent;
      border-radius: 50%;
      animation: spin 1s linear infinite;
    }
    
    @keyframes spin {
      to { transform: rotate(360deg); }
    }
    
    #loading h1 {
      margin-top: 30px;
      color: #0af;
      font-size: 24px;
      letter-spacing: 4px;
    }
    
    #loading p {
      margin-top: 10px;
      color: #888;
      font-size: 14px;
    }
  </style>
</head>
<body>
  <!-- Loading Screen -->
  <div id="loading">
    <div class="loading-spinner"></div>
    <h1>STRATOS</h1>
    <p>Initializing Earth-Satellite Simulation...</p>
  </div>
  
  <!-- 3D Canvas -->
  <div id="app"></div>
  
  <!-- Telemetry Panel -->
  <div id="telemetry-panel">
    <h2>📡 Telemetry</h2>
    <div id="telemetry-rows"></div>
  </div>
  
  <!-- Fault Panel -->
  <div id="fault-panel">
    <h2>⚠️ Fault Status</h2>
    <div class="fault-indicator">
      <div class="fault-dot" id="fault-seu"></div>
      <span>SEU (Single Event Upset)</span>
    </div>
    <div class="fault-indicator">
      <div class="fault-dot" id="fault-latchup"></div>
      <span>Latch-up</span>
    </div>
    <div class="fault-indicator">
      <div class="fault-dot" id="fault-thermal"></div>
      <span>Thermal Runaway</span>
    </div>
    <div class="fault-indicator">
      <div class="fault-dot" id="fault-memory"></div>
      <span>Memory Fault</span>
    </div>
    <div class="fault-indicator">
      <div class="fault-dot" id="fault-power"></div>
      <span>Power Fault</span>
    </div>
  </div>
  
  <!-- Action Log -->
  <div id="action-panel">
    <h2>🤖 Causal RL Agent</h2>
    <div id="action-log"></div>
  </div>
  
  <!-- Stats Panel -->
  <div id="stats-panel">
    <h2>📊 Statistics</h2>
    <div class="stat-row">
      <span>Step</span>
      <span class="stat-value" id="stat-step">0</span>
    </div>
    <div class="stat-row">
      <span>Episode</span>
      <span class="stat-value" id="stat-episode">1</span>
    </div>
    <div class="stat-row">
      <span>Total Reward</span>
      <span class="stat-value" id="stat-reward">0.00</span>
    </div>
    <div class="stat-row">
      <span>Faults Recovered</span>
      <span class="stat-value" id="stat-recovered">0</span>
    </div>
  </div>
  
  <!-- Controls -->
  <div id="controls">
    <button class="control-btn" id="btn-pause" title="Pause/Resume">⏸</button>
    <button class="control-btn" id="btn-speed" title="Speed">1x</button>
    <button class="control-btn" id="btn-reset" title="Reset">↺</button>
    <button class="control-btn" id="btn-inject" title="Inject Fault">⚡</button>
  </div>
  
  <script type="module" src="/src/main.ts"></script>
</body>
</html>
'''

MAIN_TS = '''/**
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
    // Update satellite state from backend
    if (data.telemetry) {
        satelliteState.telemetry = data.telemetry;
    }
    if (data.faults) {
        satelliteState.faults = data.faults;
    }
    if (data.action !== undefined) {
        satelliteState.action = data.action;
        addActionLog(data.step, data.action_name, data.reason || '');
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

document.getElementById('btn-inject')?.addEventListener('click', () => {
    wsClient.send({ action: 'inject_fault', fault_type: 'SEU' });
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
'''

EARTH_TS = '''/**
 * Earth rendering with textures, atmosphere, and clouds
 */

import * as THREE from 'three';

export function createEarth(): THREE.Group {
    const earthGroup = new THREE.Group();
    
    // Earth sphere
    const earthGeometry = new THREE.SphereGeometry(1, 64, 64);
    
    // Create procedural Earth texture (since we don't have actual textures yet)
    const earthMaterial = new THREE.MeshPhongMaterial({
        color: 0x2233aa,
        emissive: 0x112244,
        emissiveIntensity: 0.1,
        shininess: 25,
    });
    
    // Add procedural details using a shader
    const earthMesh = new THREE.Mesh(earthGeometry, earthMaterial);
    earthGroup.add(earthMesh);
    
    // Atmosphere glow
    const atmosphereGeometry = new THREE.SphereGeometry(1.02, 64, 64);
    const atmosphereMaterial = new THREE.ShaderMaterial({
        vertexShader: `
            varying vec3 vNormal;
            void main() {
                vNormal = normalize(normalMatrix * normal);
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
        `,
        fragmentShader: `
            varying vec3 vNormal;
            void main() {
                float intensity = pow(0.65 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 2.0);
                gl_FragColor = vec4(0.3, 0.6, 1.0, 1.0) * intensity;
            }
        `,
        blending: THREE.AdditiveBlending,
        side: THREE.BackSide,
        transparent: true,
    });
    const atmosphere = new THREE.Mesh(atmosphereGeometry, atmosphereMaterial);
    earthGroup.add(atmosphere);
    
    // Outer glow
    const glowGeometry = new THREE.SphereGeometry(1.15, 32, 32);
    const glowMaterial = new THREE.ShaderMaterial({
        vertexShader: `
            varying vec3 vNormal;
            void main() {
                vNormal = normalize(normalMatrix * normal);
                gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
            }
        `,
        fragmentShader: `
            varying vec3 vNormal;
            void main() {
                float intensity = pow(0.5 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.0);
                gl_FragColor = vec4(0.2, 0.5, 1.0, 0.5) * intensity;
            }
        `,
        blending: THREE.AdditiveBlending,
        side: THREE.BackSide,
        transparent: true,
    });
    const glow = new THREE.Mesh(glowGeometry, glowMaterial);
    earthGroup.add(glow);
    
    // Cloud layer (simple transparent sphere)
    const cloudGeometry = new THREE.SphereGeometry(1.01, 48, 48);
    const cloudMaterial = new THREE.MeshPhongMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.3,
        depthWrite: false,
    });
    const clouds = new THREE.Mesh(cloudGeometry, cloudMaterial);
    clouds.name = 'clouds';
    earthGroup.add(clouds);
    
    return earthGroup;
}

export function updateEarth(earth: THREE.Group, delta: number): void {
    // Rotate Earth
    earth.rotation.y += delta * 0.02;
    
    // Rotate clouds slightly faster
    const clouds = earth.getObjectByName('clouds');
    if (clouds) {
        clouds.rotation.y += delta * 0.025;
    }
}
'''

SATELLITE_TS = '''/**
 * Satellite model with subsystems and fault effects
 */

import * as THREE from 'three';

export interface SatelliteState {
    telemetry: {
        battery_soc: number;
        cpu_temperature: number;
        power_temperature: number;
        cpu_load: number;
        current_draw: number;
        memory_integrity: number;
        signal_stability: number;
        voltage: number;
    };
    faults: {
        seu: boolean;
        latchup: boolean;
        thermal: boolean;
        memory: boolean;
        power: boolean;
    };
    action: number | null;
    step: number;
    episode: number;
    totalReward: number;
    faultsRecovered: number;
}

export interface Satellite {
    group: THREE.Group;
    body: THREE.Mesh;
    solarPanelLeft: THREE.Mesh;
    solarPanelRight: THREE.Mesh;
    antenna: THREE.Mesh;
    cpuModule: THREE.Mesh;
    powerModule: THREE.Mesh;
    faultEffects: {
        seu: THREE.Points;
        thermal: THREE.PointLight;
        power: THREE.PointLight;
    };
}

export function createSatellite(): Satellite {
    const group = new THREE.Group();
    group.scale.setScalar(0.05);
    
    // Main body (bus)
    const bodyGeometry = new THREE.BoxGeometry(1, 0.8, 1.2);
    const bodyMaterial = new THREE.MeshStandardMaterial({
        color: 0x888888,
        metalness: 0.8,
        roughness: 0.3,
    });
    const body = new THREE.Mesh(bodyGeometry, bodyMaterial);
    group.add(body);
    
    // Gold foil thermal blanket effect
    const foilGeometry = new THREE.BoxGeometry(1.02, 0.82, 1.22);
    const foilMaterial = new THREE.MeshStandardMaterial({
        color: 0xd4af37,
        metalness: 0.9,
        roughness: 0.2,
        transparent: true,
        opacity: 0.6,
    });
    const foil = new THREE.Mesh(foilGeometry, foilMaterial);
    group.add(foil);
    
    // Solar panels
    const panelGeometry = new THREE.BoxGeometry(2.5, 0.05, 0.8);
    const panelMaterial = new THREE.MeshStandardMaterial({
        color: 0x1a237e,
        metalness: 0.3,
        roughness: 0.5,
        emissive: 0x0d1545,
        emissiveIntensity: 0.2,
    });
    
    const solarPanelLeft = new THREE.Mesh(panelGeometry, panelMaterial);
    solarPanelLeft.position.x = -1.75;
    group.add(solarPanelLeft);
    
    const solarPanelRight = new THREE.Mesh(panelGeometry, panelMaterial);
    solarPanelRight.position.x = 1.75;
    group.add(solarPanelRight);
    
    // Antenna dish
    const antennaGeometry = new THREE.ConeGeometry(0.4, 0.2, 32, 1, true);
    const antennaMaterial = new THREE.MeshStandardMaterial({
        color: 0xcccccc,
        metalness: 0.9,
        roughness: 0.1,
        side: THREE.DoubleSide,
    });
    const antenna = new THREE.Mesh(antennaGeometry, antennaMaterial);
    antenna.position.set(0, 0.6, 0);
    antenna.rotation.x = -Math.PI / 2;
    group.add(antenna);
    
    // Antenna stem
    const stemGeometry = new THREE.CylinderGeometry(0.03, 0.03, 0.3);
    const stem = new THREE.Mesh(stemGeometry, antennaMaterial);
    stem.position.set(0, 0.55, 0);
    group.add(stem);
    
    // CPU module (internal indicator)
    const cpuGeometry = new THREE.BoxGeometry(0.3, 0.2, 0.3);
    const cpuMaterial = new THREE.MeshStandardMaterial({
        color: 0x00ff00,
        emissive: 0x00ff00,
        emissiveIntensity: 0.5,
    });
    const cpuModule = new THREE.Mesh(cpuGeometry, cpuMaterial);
    cpuModule.position.set(0.25, 0, 0.3);
    group.add(cpuModule);
    
    // Power module
    const powerGeometry = new THREE.BoxGeometry(0.3, 0.2, 0.3);
    const powerMaterial = new THREE.MeshStandardMaterial({
        color: 0x00aaff,
        emissive: 0x00aaff,
        emissiveIntensity: 0.3,
    });
    const powerModule = new THREE.Mesh(powerGeometry, powerMaterial);
    powerModule.position.set(-0.25, 0, 0.3);
    group.add(powerModule);
    
    // Fault effects
    
    // SEU sparkles
    const seuGeometry = new THREE.BufferGeometry();
    const seuPositions = new Float32Array(50 * 3);
    for (let i = 0; i < seuPositions.length; i++) {
        seuPositions[i] = (Math.random() - 0.5) * 1.5;
    }
    seuGeometry.setAttribute('position', new THREE.BufferAttribute(seuPositions, 3));
    const seuMaterial = new THREE.PointsMaterial({
        color: 0x00ffff,
        size: 0.05,
        transparent: true,
        opacity: 0,
    });
    const seuEffect = new THREE.Points(seuGeometry, seuMaterial);
    group.add(seuEffect);
    
    // Thermal glow
    const thermalLight = new THREE.PointLight(0xff4400, 0, 2);
    thermalLight.position.set(0, 0, 0);
    group.add(thermalLight);
    
    // Power surge light
    const powerLight = new THREE.PointLight(0xffff00, 0, 2);
    powerLight.position.set(-0.25, 0, 0.3);
    group.add(powerLight);
    
    return {
        group,
        body,
        solarPanelLeft,
        solarPanelRight,
        antenna,
        cpuModule,
        powerModule,
        faultEffects: {
            seu: seuEffect,
            thermal: thermalLight,
            power: powerLight,
        },
    };
}

export function updateSatellite(satellite: Satellite, state: SatelliteState, delta: number): void {
    // Update CPU module color based on load
    const cpuMat = satellite.cpuModule.material as THREE.MeshStandardMaterial;
    const cpuHeat = state.telemetry.cpu_temperature;
    cpuMat.emissiveIntensity = 0.3 + cpuHeat * 0.7;
    cpuMat.emissive.setHSL(0.3 - cpuHeat * 0.3, 1, 0.5);
    
    // Update power module based on battery
    const powerMat = satellite.powerModule.material as THREE.MeshStandardMaterial;
    powerMat.emissiveIntensity = state.telemetry.battery_soc * 0.5;
    
    // Solar panel slight movement
    satellite.solarPanelLeft.rotation.x = Math.sin(Date.now() / 2000) * 0.05;
    satellite.solarPanelRight.rotation.x = -Math.sin(Date.now() / 2000) * 0.05;
    
    // Fault effects
    
    // SEU sparkles
    const seuMat = satellite.faultEffects.seu.material as THREE.PointsMaterial;
    seuMat.opacity = state.faults.seu ? 0.8 : Math.max(0, seuMat.opacity - delta * 2);
    if (state.faults.seu) {
        const positions = satellite.faultEffects.seu.geometry.attributes.position.array as Float32Array;
        for (let i = 0; i < positions.length; i += 3) {
            positions[i] += (Math.random() - 0.5) * 0.1;
            positions[i + 1] += (Math.random() - 0.5) * 0.1;
            positions[i + 2] += (Math.random() - 0.5) * 0.1;
        }
        satellite.faultEffects.seu.geometry.attributes.position.needsUpdate = true;
    }
    
    // Thermal glow
    satellite.faultEffects.thermal.intensity = state.faults.thermal ? 
        2 + Math.sin(Date.now() / 100) * 0.5 : 
        Math.max(0, satellite.faultEffects.thermal.intensity - delta * 5);
    
    // Power surge
    satellite.faultEffects.power.intensity = state.faults.power || state.faults.latchup ?
        3 * Math.abs(Math.sin(Date.now() / 50)) :
        Math.max(0, satellite.faultEffects.power.intensity - delta * 5);
}
'''

WEBSOCKET_CLIENT_TS = '''/**
 * WebSocket client for connecting to STRATOS backend
 */

export class WebSocketClient {
    private ws: WebSocket | null = null;
    private url: string;
    private reconnectInterval: number = 5000;
    private messageHandler: ((data: any) => void) | null = null;
    private connectHandler: (() => void) | null = null;
    private disconnectHandler: (() => void) | null = null;
    private connected: boolean = false;

    constructor(url: string) {
        this.url = url;
        this.connect();
    }

    private connect(): void {
        try {
            this.ws = new WebSocket(this.url);
            
            this.ws.onopen = () => {
                console.log('WebSocket connected');
                this.connected = true;
                if (this.connectHandler) {
                    this.connectHandler();
                }
            };
            
            this.ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    if (this.messageHandler) {
                        this.messageHandler(data);
                    }
                } catch (e) {
                    console.error('Failed to parse message:', e);
                }
            };
            
            this.ws.onclose = () => {
                console.log('WebSocket disconnected');
                this.connected = false;
                if (this.disconnectHandler) {
                    this.disconnectHandler();
                }
                // Attempt to reconnect
                setTimeout(() => this.connect(), this.reconnectInterval);
            };
            
            this.ws.onerror = (error) => {
                console.error('WebSocket error:', error);
            };
        } catch (e) {
            console.error('Failed to connect:', e);
            setTimeout(() => this.connect(), this.reconnectInterval);
        }
    }

    public send(data: object): void {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify(data));
        }
    }

    public onMessage(handler: (data: any) => void): void {
        this.messageHandler = handler;
    }

    public onConnect(handler: () => void): void {
        this.connectHandler = handler;
    }

    public onDisconnect(handler: () => void): void {
        this.disconnectHandler = handler;
    }

    public isConnected(): boolean {
        return this.connected;
    }
}
'''

TELEMETRY_PANEL_TS = '''/**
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
    0: 'NO_ACTION',
    1: 'SUBSYSTEM_RESET',
    2: 'MEMORY_SCRUB',
    3: 'LOAD_SHEDDING',
    4: 'POWER_CYCLE',
    5: 'THERMAL_THROTTLING',
    6: 'ISOLATE_SUBSYSTEM',
};

let actionLogEntries: HTMLElement[] = [];
const MAX_LOG_ENTRIES = 10;

export function addActionLog(step: number, action: string | number, reason: string): void {
    const logContainer = document.getElementById('action-log');
    if (!logContainer) return;
    
    const actionName = typeof action === 'number' ? ACTION_NAMES[action] : action;
    
    const entry = document.createElement('div');
    entry.className = 'action-entry';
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
'''

# =============================================================================
# BACKEND FILES
# =============================================================================

SERVER_PY = '''"""
STRATOS Earth-Satellite Visualization - Backend Server
FastAPI WebSocket server that runs the STRATOS environment with Causal RL

Run: python server.py
"""

import asyncio
import json
import sys
import os
from pathlib import Path
from typing import Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np

# Import STRATOS components
from stratos.environment import StratosEnv, FaultInjector, INTENSITY_PROFILES
from stratos.environment.gym_env import StratosGymEnv
from stratos.environment.actions import ActionType
from stratos.environment.state_model import OBS_KEYS

# Try to load the Causal RL policy
try:
    from stratos.causal.scm import PureCausalPolicy
    CAUSAL_POLICY_PATH = PROJECT_ROOT / "models" / "causal" / "causal_policy_final.pkl"
    if CAUSAL_POLICY_PATH.exists():
        causal_policy = PureCausalPolicy.load(str(CAUSAL_POLICY_PATH))
        print(f"✓ Loaded Causal RL policy from {CAUSAL_POLICY_PATH}")
    else:
        causal_policy = None
        print("⚠ Causal policy not found, using heuristic fallback")
except Exception as e:
    causal_policy = None
    print(f"⚠ Could not load Causal policy: {e}")

app = FastAPI(title="STRATOS Visualization Backend")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SimulationManager:
    """Manages the STRATOS simulation state."""
    
    def __init__(self):
        self.env: Optional[StratosGymEnv] = None
        self.obs: Optional[np.ndarray] = None
        self.step_count = 0
        self.episode = 1
        self.total_reward = 0
        self.running = True   # Start running immediately
        self.speed = 4.0      # Default to 4x speed for faster simulation
        self.radiation_profile = "medium"
        
    def reset(self, profile: str = "medium"):
        """Reset the environment."""
        self.radiation_profile = profile
        fault_injector = FaultInjector(INTENSITY_PROFILES[profile])
        self.env = StratosGymEnv(
            fault_injector=fault_injector,
            reward_version="v2",
        )
        self.obs, info = self.env.reset()
        self.step_count = 0
        self.total_reward = 0
        return self._get_state(info)
    
    def step(self, action: Optional[int] = None):
        """Execute one step with optional action override."""
        if self.env is None:
            self.reset()
        
        # Get action from Causal RL policy if no override
        if action is None:
            if causal_policy is not None:
                core_state = self.env.env.state if hasattr(self.env, 'env') else None
                action, decision_info = causal_policy.select_action(self.obs, core_state)
            else:
                # Heuristic fallback
                action = self._heuristic_action()
                decision_info = {"reason": "heuristic"}
        else:
            decision_info = {"reason": "manual_override"}
        
        # Execute step
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.obs = obs
        self.step_count += 1
        self.total_reward += reward
        
        state = self._get_state(info)
        state["action"] = int(action)
        state["action_name"] = ActionType(action).name
        state["reward"] = float(reward)
        state["reason"] = decision_info.get("reason", "")
        state["terminated"] = terminated
        state["truncated"] = truncated
        
        if terminated and not truncated:
            # Episode ended - satellite failed
            self.episode += 1
            self.reset(self.radiation_profile)
        
        return state
    
    def _get_state(self, info: dict = None) -> dict:
        """Get current state as JSON-serializable dict."""
        if self.obs is None:
            return {}
        
        # Build telemetry dict from observation - OBS_KEYS order:
        # 0:voltage, 1:current_draw, 2:battery_soc, 3:cpu_temperature,
        # 4:power_temperature, 5:memory_integrity, 6:cpu_load,
        # 7:seu_flag, 8:latchup_flag, 9:thermal_fault_flag,
        # 10:memory_fault_flag, 11:power_fault_flag, 12:recent_fault_count
        
        # Direct index access for clarity
        telemetry = {
            "voltage": float(self.obs[0]),
            "current_draw": float(self.obs[1]),
            "battery_soc": float(self.obs[2]),
            "cpu_temperature": float(self.obs[3]),
            "power_temperature": float(self.obs[4]),
            "memory_integrity": float(self.obs[5]),
            "cpu_load": float(self.obs[6]),
        }
        
        faults = {
            "seu": bool(self.obs[7] > 0.5),
            "latchup": bool(self.obs[8] > 0.5),
            "thermal": bool(self.obs[9] > 0.5),
            "memory": bool(self.obs[10] > 0.5),
            "power": bool(self.obs[11] > 0.5),
        }
        
        # Debug: print actual values every 100 steps
        if self.step_count % 100 == 0:
            print(f"[Step {self.step_count}] battery={telemetry['battery_soc']:.3f} "
                  f"cpu_temp={telemetry['cpu_temperature']:.3f} "
                  f"mem={telemetry['memory_integrity']:.3f} "
                  f"faults={sum(faults.values())}")
        
        return {
            "step": self.step_count,
            "episode": self.episode,
            "telemetry": telemetry,
            "faults": faults,
            "totalReward": self.total_reward,
        }
    
    def _heuristic_action(self) -> int:
        """Simple heuristic fallback if no causal policy."""
        if self.obs is None:
            return 0
        
        # Check fault flags
        seu = self.obs[7] > 0.5 if len(self.obs) > 7 else False
        latchup = self.obs[8] > 0.5 if len(self.obs) > 8 else False
        thermal = self.obs[9] > 0.5 if len(self.obs) > 9 else False
        memory = self.obs[10] > 0.5 if len(self.obs) > 10 else False
        power = self.obs[11] > 0.5 if len(self.obs) > 11 else False
        
        if thermal:
            return 5  # THERMAL_THROTTLING
        if latchup or power:
            return 4  # POWER_CYCLE
        if seu or memory:
            return 2  # MEMORY_SCRUB
        
        # Check temperature
        cpu_temp = self.obs[3] if len(self.obs) > 3 else 0.3
        if cpu_temp > 0.7:
            return 5  # THERMAL_THROTTLING
        if cpu_temp > 0.5:
            return 3  # LOAD_SHEDDING
        
        return 0  # NO_ACTION
    
    def inject_fault(self, fault_type: str):
        """Manually inject a fault by directly modifying the observation."""
        if self.env is None or self.obs is None:
            return
        
        # Map fault type to observation index
        fault_indices = {
            "SEU": 7,           # seu_flag
            "LATCH_UP": 8,      # latchup_flag
            "THERMAL": 9,       # thermal_fault_flag
            "MEMORY": 10,       # memory_fault_flag
            "POWER": 11,        # power_fault_flag
        }
        
        idx = fault_indices.get(fault_type.upper())
        if idx is not None:
            # Set the fault flag to 1
            self.obs[idx] = 1.0
            print(f"✓ Injected {fault_type} fault (obs[{idx}] = 1.0)")
        else:
            print(f"Unknown fault type: {fault_type}")


# Global simulation manager
sim = SimulationManager()


@app.get("/")
async def root():
    return {"status": "STRATOS Visualization Backend running"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("Client connected")
    
    # Initialize simulation
    state = sim.reset()
    await websocket.send_json(state)
    
    try:
        # Run simulation loop
        while True:
            # Check for incoming messages (non-blocking)
            try:
                # Faster timeout = more steps per second
                # At speed=4, timeout=0.0125s = 80 steps/sec
                data = await asyncio.wait_for(
                    websocket.receive_json(),
                    timeout=0.05 / sim.speed  # Much faster!
                )
                
                # Handle commands
                if data.get("action") == "reset":
                    state = sim.reset(data.get("profile", "medium"))
                    await websocket.send_json(state)
                elif data.get("action") == "inject_fault":
                    sim.inject_fault(data.get("fault_type", "SEU"))
                elif data.get("action") == "set_speed":
                    sim.speed = float(data.get("speed", 1.0))
                elif data.get("action") == "pause":
                    sim.running = False
                elif data.get("action") == "resume":
                    sim.running = True
                elif data.get("action") == "step":
                    # Manual action override
                    action = data.get("action_id")
                    state = sim.step(action)
                    await websocket.send_json(state)
                    
            except asyncio.TimeoutError:
                # No message received, run simulation step
                if sim.running:
                    state = sim.step()
                    await websocket.send_json(state)
                    
    except WebSocketDisconnect:
        print("Client disconnected")


if __name__ == "__main__":
    print("=" * 60)
    print("STRATOS Earth-Satellite Visualization Backend")
    print("=" * 60)
    print()
    print("Starting server on http://localhost:8000")
    print("WebSocket endpoint: ws://localhost:8000/ws")
    print()
    print("Press Ctrl+C to stop")
    print()
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''

PROTOCOL_PY = '''"""
WebSocket protocol definitions for STRATOS visualization
"""

from dataclasses import dataclass
from typing import Dict, Optional, List
import json


@dataclass
class TelemetryMessage:
    """Telemetry data sent from backend to frontend."""
    step: int
    episode: int
    telemetry: Dict[str, float]
    faults: Dict[str, bool]
    action: Optional[int] = None
    action_name: Optional[str] = None
    reason: Optional[str] = None
    reward: float = 0.0
    total_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False
    
    def to_json(self) -> str:
        return json.dumps(self.__dict__)
    
    @classmethod
    def from_dict(cls, data: dict) -> "TelemetryMessage":
        return cls(**data)


@dataclass  
class CommandMessage:
    """Command sent from frontend to backend."""
    action: str  # "reset", "step", "pause", "resume", "inject_fault", "set_speed"
    action_id: Optional[int] = None
    fault_type: Optional[str] = None
    speed: Optional[float] = None
    profile: Optional[str] = None
    
    def to_json(self) -> str:
        return json.dumps({k: v for k, v in self.__dict__.items() if v is not None})
    
    @classmethod
    def from_json(cls, data: str) -> "CommandMessage":
        d = json.loads(data)
        return cls(**d)


# Observation key mapping (index -> name)
OBS_KEYS = [
    "voltage",
    "current_draw", 
    "battery_soc",
    "cpu_temperature",
    "power_temperature",
    "memory_integrity",
    "cpu_load",
    "seu_flag",
    "latchup_flag",
    "thermal_fault_flag",
    "memory_fault_flag",
    "power_fault_flag",
    "recent_fault_count",
]

# Action mapping (id -> name)
ACTION_NAMES = {
    0: "NO_ACTION",
    1: "SUBSYSTEM_RESET",
    2: "MEMORY_SCRUB",
    3: "LOAD_SHEDDING",
    4: "POWER_CYCLE",
    5: "THERMAL_THROTTLING",
    6: "ISOLATE_SUBSYSTEM",
}
'''

FRONTEND_README = '''# STRATOS Earth-Satellite Visualization - Frontend

3D visualization of satellite orbiting Earth with real-time Causal RL fault recovery.

## Setup

```bash
npm install
npm run dev
```

## Textures

For best visuals, download Earth textures from NASA Visible Earth:
- https://visibleearth.nasa.gov/collection/1484/blue-marble

Place in `public/textures/`:
- `earth_day.jpg` - Daytime Earth texture
- `earth_night.jpg` - City lights at night  
- `earth_clouds.jpg` - Cloud layer
- `earth_bump.jpg` - Surface bump map
- `earth_specular.jpg` - Ocean specular map

The app will work without these (using procedural textures).

## Architecture

```
src/
├── main.ts              # Entry point, scene setup
├── earth/
│   └── Earth.ts         # Earth with atmosphere, clouds
├── satellite/
│   └── Satellite.ts     # Satellite model and fault effects
├── ui/
│   └── TelemetryPanel.ts # HUD updates
└── connection/
    └── WebSocketClient.ts # Backend communication
```
'''

BACKEND_README = '''# STRATOS Earth-Satellite Visualization - Backend

FastAPI WebSocket server running STRATOS environment with Causal RL.

## Setup

```bash
pip install fastapi uvicorn websockets
python server.py
```

## Endpoints

- `GET /` - Health check
- `WebSocket /ws` - Real-time simulation stream

## Protocol

### Server -> Client (JSON)
```json
{
    "step": 42,
    "episode": 1,
    "telemetry": {
        "battery_soc": 0.85,
        "cpu_temperature": 0.32,
        ...
    },
    "faults": {
        "seu": false,
        "latchup": false,
        ...
    },
    "action": 3,
    "action_name": "LOAD_SHEDDING",
    "reason": "thermal_prevention",
    "reward": 0.87,
    "terminated": false
}
```

### Client -> Server (JSON)
```json
{"action": "reset", "profile": "medium"}
{"action": "inject_fault", "fault_type": "SEU"}
{"action": "set_speed", "speed": 2.0}
{"action": "step", "action_id": 5}
```
'''

VIZ_README = '''# STRATOS Earth-Satellite 3D Visualization

Photorealistic 3D simulation of a satellite orbiting Earth with real-time Causal RL fault recovery.

## Features

- 🌍 **Photorealistic Earth** - Atmosphere, clouds, day/night cycle
- 🛰️ **Detailed Satellite** - Solar panels, antenna, thermal radiators
- ⚡ **Fault Visualization** - SEU sparkles, thermal glow, power surges
- 🤖 **Causal RL Agent** - Pure do-calculus decisions displayed live
- 📊 **Telemetry Dashboard** - All 13 observation variables

## Quick Start

```bash
# 1. Create directories and files
python setup_visualization.py

# 2. Install frontend dependencies
cd visualization/frontend
npm install

# 3. Start backend (in one terminal)
cd visualization/backend
python server.py

# 4. Start frontend (in another terminal)
cd visualization/frontend
npm run dev

# 5. Open http://localhost:5173
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Browser (Three.js)                     │
│  ┌──────────┐  ┌──────────┐  ┌─────────────────────┐   │
│  │  Earth   │  │ Satellite │  │ Telemetry Dashboard│   │
│  └──────────┘  └──────────┘  └─────────────────────┘   │
└──────────────────────WebSocket───────────────────────────┘
                           │
               ┌───────────▼───────────┐
               │   Python Backend      │
               │  - STRATOS Env        │
               │  - Causal RL Policy   │
               └───────────────────────┘
```

## Controls

- **⏸ Pause/Resume** - Stop/start simulation
- **1x Speed** - Cycle through speeds (0.5x, 1x, 2x, 4x)
- **↺ Reset** - Start new episode
- **⚡ Inject** - Manually trigger fault

## Satellite Subsystems

| Component | Visual | STRATOS Variables |
|-----------|--------|-------------------|
| Solar Panels | Blue wings | battery_soc, current_draw |
| Main Body | Gold foil | cpu_temperature |
| CPU Module | Green glow | cpu_load, seu_flag |
| Power Module | Blue glow | voltage, battery_soc |
| Antenna | Silver dish | signal_stability |

## Fault Effects

| Fault | Visual Effect |
|-------|---------------|
| SEU | Blue sparkle particles |
| Latch-up | Yellow power surge |
| Thermal Runaway | Orange/red glow |
| Memory Fault | Green flicker |
| Power Fault | Yellow flashes |
'''

# =============================================================================
# FILE WRITING
# =============================================================================

FILES = {
    # Frontend
    "visualization/frontend/package.json": PACKAGE_JSON,
    "visualization/frontend/vite.config.ts": VITE_CONFIG,
    "visualization/frontend/tsconfig.json": TSCONFIG,
    "visualization/frontend/index.html": INDEX_HTML,
    "visualization/frontend/src/main.ts": MAIN_TS,
    "visualization/frontend/src/earth/Earth.ts": EARTH_TS,
    "visualization/frontend/src/satellite/Satellite.ts": SATELLITE_TS,
    "visualization/frontend/src/connection/WebSocketClient.ts": WEBSOCKET_CLIENT_TS,
    "visualization/frontend/src/ui/TelemetryPanel.ts": TELEMETRY_PANEL_TS,
    "visualization/frontend/README.md": FRONTEND_README,
    
    # Backend
    "visualization/backend/server.py": SERVER_PY,
    "visualization/backend/protocol.py": PROTOCOL_PY,
    "visualization/backend/README.md": BACKEND_README,
    
    # Root
    "visualization/README.md": VIZ_README,
}


def main():
    print("=" * 60)
    print("STRATOS Earth-Satellite Visualization Setup")
    print("=" * 60)
    print()
    
    # Create directories
    print("Creating directories...")
    for d in DIRECTORIES:
        path = BASE_DIR / d
        path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {d}")
    
    # Write files
    print()
    print("Writing files...")
    for filepath, content in FILES.items():
        path = BASE_DIR / filepath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"  ✓ {filepath}")
    
    print()
    print("=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print()
    print("  1. Install frontend dependencies:")
    print("     cd visualization/frontend")
    print("     npm install")
    print()
    print("  2. Start the backend server:")
    print("     cd visualization/backend")
    print("     python server.py")
    print()
    print("  3. Start the frontend (in another terminal):")
    print("     cd visualization/frontend")
    print("     npm run dev")
    print()
    print("  4. Open http://localhost:5173 in your browser")
    print()
    print("Optional: Download Earth textures from NASA Visible Earth")
    print("  https://visibleearth.nasa.gov/collection/1484/blue-marble")
    print()


if __name__ == "__main__":
    main()
