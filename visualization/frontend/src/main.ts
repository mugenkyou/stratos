/**
 * STRATOS 3D view: live sandbox or read-only replay of a stored run.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { createEarth, updateEarth } from "./earth/Earth";
import {
  createSatellite,
  updateSatellite,
  SatelliteState,
} from "./satellite/Satellite";
import { WebSocketClient } from "./connection/WebSocketClient";
import { applyMode, loadControllers, NO_FLAGS, type Frame } from "./connection/frame";
import {
  updateTelemetryUI,
  updateFaultUI,
  addActionLog,
  updateStatsUI,
} from "./ui/TelemetryPanel";
import { initChart, addChartData, resetChart } from "./ui/FaultRecoveryChart";

// Scene setup
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(
  60,
  window.innerWidth / window.innerHeight,
  0.1,
  10000,
);
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });

renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.2;
document.getElementById("app")!.appendChild(renderer.domElement);

// Camera position - moved back for bigger satellite
camera.position.set(0, 2.5, 6);

// Controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.05;
controls.minDistance = 2.5;
controls.maxDistance = 25;

// Lighting - enhanced for better satellite visibility
const ambientLight = new THREE.AmbientLight(0x8090a0, 1.2); // Brighter ambient
scene.add(ambientLight);

const sunLight = new THREE.DirectionalLight(0xffffff, 3.0);
sunLight.position.set(5, 3, 5);
scene.add(sunLight);

// Strong fill light from opposite side for shadow areas
const fillLight = new THREE.DirectionalLight(0x6688cc, 1.0);
fillLight.position.set(-5, -2, -3);
scene.add(fillLight);

// Rim light for satellite visibility
const rimLight = new THREE.DirectionalLight(0xaaccff, 1.2);
rimLight.position.set(0, 5, -5);
scene.add(rimLight);

// Additional front light to illuminate satellite
const frontLight = new THREE.DirectionalLight(0xffffff, 0.8);
frontLight.position.set(0, 0, 10);
scene.add(frontLight);

// Hemisphere light for natural sky/ground lighting
const hemiLight = new THREE.HemisphereLight(0xaabbff, 0x444466, 0.6);
scene.add(hemiLight);

// ============ SUN ============
// Create a glowing Sun far away
const sunGroup = new THREE.Group();

// Sun sphere (emissive)
const sunGeometry = new THREE.SphereGeometry(15, 64, 64);
const sunMaterial = new THREE.MeshBasicMaterial({
  color: 0xffdd44,
});
const sunMesh = new THREE.Mesh(sunGeometry, sunMaterial);
sunGroup.add(sunMesh);

// Sun glow (inner)
const sunGlowGeometry = new THREE.SphereGeometry(18, 32, 32);
const sunGlowMaterial = new THREE.ShaderMaterial({
  uniforms: {
    glowColor: { value: new THREE.Color(0xffaa00) },
    intensity: { value: 1.5 },
  },
  vertexShader: `
        varying vec3 vNormal;
        void main() {
            vNormal = normalize(normalMatrix * normal);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
  fragmentShader: `
        uniform vec3 glowColor;
        uniform float intensity;
        varying vec3 vNormal;
        void main() {
            float glow = pow(0.6 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 2.0);
            gl_FragColor = vec4(glowColor * intensity, glow * 0.8);
        }
    `,
  transparent: true,
  blending: THREE.AdditiveBlending,
  side: THREE.BackSide,
});
const sunGlow = new THREE.Mesh(sunGlowGeometry, sunGlowMaterial);
sunGroup.add(sunGlow);

// Sun corona (outer glow)
const coronaGeometry = new THREE.SphereGeometry(25, 32, 32);
const coronaMaterial = new THREE.ShaderMaterial({
  uniforms: {
    glowColor: { value: new THREE.Color(0xff6600) },
  },
  vertexShader: `
        varying vec3 vNormal;
        void main() {
            vNormal = normalize(normalMatrix * normal);
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
    `,
  fragmentShader: `
        uniform vec3 glowColor;
        varying vec3 vNormal;
        void main() {
            float intensity = pow(0.4 - dot(vNormal, vec3(0.0, 0.0, 1.0)), 3.0);
            gl_FragColor = vec4(glowColor, intensity * 0.4);
        }
    `,
  transparent: true,
  blending: THREE.AdditiveBlending,
  side: THREE.BackSide,
});
const corona = new THREE.Mesh(coronaGeometry, coronaMaterial);
sunGroup.add(corona);

// Position Sun far away
sunGroup.position.set(150, 50, 150);
scene.add(sunGroup);

// ============ RADIATION PARTICLES ============
// Create radiation particle system for solar radiation visualization
const RADIATION_COUNT = 2000;
const radiationGeometry = new THREE.BufferGeometry();
const radiationPositions = new Float32Array(RADIATION_COUNT * 3);
const radiationVelocities = new Float32Array(RADIATION_COUNT * 3);
const radiationColors = new Float32Array(RADIATION_COUNT * 3);
const radiationSizes = new Float32Array(RADIATION_COUNT);

// Initialize radiation particles
for (let i = 0; i < RADIATION_COUNT; i++) {
  // Start from Sun direction
  const t = Math.random();
  radiationPositions[i * 3] = 100 - t * 150; // x: from Sun toward Earth
  radiationPositions[i * 3 + 1] = 30 + (Math.random() - 0.5) * 60; // y: spread
  radiationPositions[i * 3 + 2] = 100 - t * 150; // z: from Sun toward Earth

  // Velocity toward Earth
  radiationVelocities[i * 3] = -0.8 - Math.random() * 0.4;
  radiationVelocities[i * 3 + 1] = (Math.random() - 0.5) * 0.2;
  radiationVelocities[i * 3 + 2] = -0.8 - Math.random() * 0.4;

  // Color: yellow/orange/white mix
  const colorChoice = Math.random();
  if (colorChoice < 0.4) {
    radiationColors[i * 3] = 1.0; // R
    radiationColors[i * 3 + 1] = 0.8; // G
    radiationColors[i * 3 + 2] = 0.2; // B - yellow
  } else if (colorChoice < 0.7) {
    radiationColors[i * 3] = 1.0;
    radiationColors[i * 3 + 1] = 0.5;
    radiationColors[i * 3 + 2] = 0.1; // orange
  } else {
    radiationColors[i * 3] = 1.0;
    radiationColors[i * 3 + 1] = 1.0;
    radiationColors[i * 3 + 2] = 0.8; // white-ish
  }

  radiationSizes[i] = 0.3 + Math.random() * 0.5;
}

radiationGeometry.setAttribute(
  "position",
  new THREE.BufferAttribute(radiationPositions, 3),
);
radiationGeometry.setAttribute(
  "color",
  new THREE.BufferAttribute(radiationColors, 3),
);
radiationGeometry.setAttribute(
  "size",
  new THREE.BufferAttribute(radiationSizes, 1),
);

const radiationMaterial = new THREE.PointsMaterial({
  size: 0.4,
  vertexColors: true,
  transparent: true,
  opacity: 0.8,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});

const radiationParticles = new THREE.Points(
  radiationGeometry,
  radiationMaterial,
);
radiationParticles.visible = false; // Hidden by default (profile = "none")
scene.add(radiationParticles);

// Radiation intensity settings per profile
const RADIATION_SETTINGS: Record<
  string,
  { visible: boolean; speed: number; density: number; color: THREE.Color }
> = {
  none: {
    visible: false,
    speed: 0,
    density: 0,
    color: new THREE.Color(0xffaa00),
  },
  low: {
    visible: true,
    speed: 0.3,
    density: 0.3,
    color: new THREE.Color(0xffdd66),
  },
  medium: {
    visible: true,
    speed: 0.6,
    density: 0.6,
    color: new THREE.Color(0xffaa33),
  },
  high: {
    visible: true,
    speed: 1.0,
    density: 0.85,
    color: new THREE.Color(0xff6600),
  },
  storm: {
    visible: true,
    speed: 1.8,
    density: 1.0,
    color: new THREE.Color(0xff3300),
  },
};

let currentRadiationSettings = RADIATION_SETTINGS["none"];

// Function to update radiation based on profile
function updateRadiationProfile(profile: string) {
  currentRadiationSettings =
    RADIATION_SETTINGS[profile] || RADIATION_SETTINGS["none"];
  radiationParticles.visible = currentRadiationSettings.visible;

  // Update corona color based on activity
  if (coronaMaterial.uniforms) {
    coronaMaterial.uniforms.glowColor.value = currentRadiationSettings.color;
  }

}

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
starsGeometry.setAttribute(
  "position",
  new THREE.BufferAttribute(starPositions, 3),
);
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
    voltage: 0.85,
  },
  faults: {
    seu: false,
    latchup: false,
    thermal: false,
    memory: false,
    power: false,
  },
  action: null,
  step: 0,
  episode: 1,
  totalReward: 0,
  faultsRecovered: null,
};

// View state
let isPaused = false;
let simSpeed = 1;
let orbitAngle = 0;
let radiationShown = "";

const BGM_URL = "/audio/space.bg.mp3";
let bgmAudio: HTMLAudioElement | null = null;

function getOrCreateBackgroundAudio(): HTMLAudioElement {
  if (bgmAudio) {
    return bgmAudio;
  }

  const audio = new Audio(BGM_URL);
  audio.loop = true;
  audio.preload = "auto";
  audio.volume = 0.45;

  audio.addEventListener("error", () => {
    console.warn("Failed to load background music file:", BGM_URL);
  });

  bgmAudio = audio;
  return audio;
}

async function toggleBackgroundMusic() {
  const btn = document.getElementById("btn-music");
  if (!btn) return;

  try {
    const audio = getOrCreateBackgroundAudio();

    if (audio.paused) {
      await audio.play();
      btn.textContent = "🎵";
      btn.setAttribute("title", "Pause Music");
    } else {
      audio.pause();
      btn.textContent = "🔇";
      btn.setAttribute("title", "Play Music");
    }
  } catch (error) {
    console.warn("Could not toggle background music.", error);
    btn.textContent = "🔇";
    btn.setAttribute("title", "Music Unavailable");
  }
}

// Initialize the fault recovery chart
initChart();

const wsClient = new WebSocketClient();
const controllerSelect = document.getElementById("ctrl-controller") as HTMLSelectElement;
const scenarioSelect = document.getElementById("ctrl-scenario") as HTMLSelectElement;
const speedSelect = document.getElementById("ctrl-speed") as HTMLSelectElement;

void loadControllers(controllerSelect);

wsClient.onMessage((frame: Frame) => {
  applyMode(frame);
  if (frame.reset || (frame.mode === "replay" && frame.step === 0)) resetChart();
  if (frame.radiation_profile !== radiationShown) {
    radiationShown = frame.radiation_profile;
    updateRadiationProfile(radiationShown);
    scenarioSelect.value = radiationShown;
  }
  if (frame.mode === "sandbox") controllerSelect.value = frame.controller;

  document.getElementById("fault-source")!.textContent = frame.truth ? "(simulator truth)" : "(hidden)";

  satelliteState = {
    telemetry: { ...satelliteState.telemetry, ...frame.telemetry },
    faults: frame.truth?.flags ?? NO_FLAGS,
    action: frame.action_id,
    step: frame.step,
    episode: frame.episode,
    totalReward: frame.total_reward,
    faultsRecovered: frame.truth ? frame.truth.recovered : null,
  };

  for (const f of frame.truth?.new_faults ?? []) {
    addActionLog(frame.step, `FAULT ${f.fault}`, `severity ${f.severity}`, "fault");
  }
  if (frame.action_id) addActionLog(frame.step, frame.action_name!, frame.reason, "action");
  for (const f of frame.truth?.recoveries ?? []) {
    addActionLog(frame.step, `RECOVERED ${f.fault}`, `verified, ${f.steps_to_recovery} steps`, "recovered");
  }
  if (frame.end_reason) addActionLog(frame.step, "EPISODE ENDED", frame.end_reason, "fault");

  addChartData({
    step: frame.step,
    faultCount: Object.values(satelliteState.faults).filter(Boolean).length,
    action: Boolean(frame.action_id),
    reward: frame.reward,
    newFault: Boolean(frame.truth?.new_faults.length),
    recovered: Boolean(frame.truth?.recoveries.length),
  });
});

wsClient.onConnection((connected) => {
  document.getElementById("loading")?.classList.add("hidden");
  const badge = document.getElementById("mode-badge");
  if (!connected && badge) badge.textContent = "DISCONNECTED: no live data. Retrying…";
});

// UI Controls
document.getElementById("btn-pause")?.addEventListener("click", () => {
  isPaused = !isPaused;
  wsClient.send({ action: isPaused ? "pause" : "resume" });
  const btn = document.getElementById("btn-pause");
  if (btn) btn.textContent = isPaused ? "▶" : "⏸";
});

speedSelect.addEventListener("change", () => {
  simSpeed = parseFloat(speedSelect.value) || 1;
  wsClient.send({ action: "set_speed", speed: simSpeed });
});

document.getElementById("ctrl-reset")?.addEventListener("click", () => {
  wsClient.sendSandbox({ action: "reset" });
});

for (const select of [scenarioSelect, controllerSelect]) {
  select.addEventListener("change", () => {
    wsClient.sendSandbox({
      action: "reset",
      profile: scenarioSelect.value,
      controller: controllerSelect.value,
    });
  });
}

document.getElementById("btn-music")?.addEventListener("click", () => {
  void toggleBackgroundMusic();
});

document.querySelectorAll<HTMLButtonElement>(".inject-btn").forEach((button) => {
  button.addEventListener("click", () => {
    wsClient.sendSandbox({ action: "inject_fault", fault_type: button.dataset.fault, severity: 2 });
  });
});

// Animation loop
function animate() {
  requestAnimationFrame(animate);

  const delta = 0.016 * simSpeed;
  const time = Date.now() * 0.001;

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
      satellite.group.position.z + Math.cos(orbitAngle),
    );

    // Update visuals
    updateEarth(earth, delta);
    updateSatellite(satellite, satelliteState, delta);

    // ============ ANIMATE RADIATION PARTICLES ============
    if (currentRadiationSettings.visible && radiationParticles.visible) {
      const positions = radiationGeometry.attributes.position
        .array as Float32Array;
      const speed = currentRadiationSettings.speed;
      const density = currentRadiationSettings.density;

      for (let i = 0; i < RADIATION_COUNT; i++) {
        // Only animate a portion based on density
        if (Math.random() > density) continue;

        // Move particles toward Earth
        positions[i * 3] += radiationVelocities[i * 3] * speed;
        positions[i * 3 + 1] += radiationVelocities[i * 3 + 1] * speed;
        positions[i * 3 + 2] += radiationVelocities[i * 3 + 2] * speed;

        // Reset particles that reach Earth area
        const dist = Math.sqrt(
          positions[i * 3] ** 2 +
            positions[i * 3 + 1] ** 2 +
            positions[i * 3 + 2] ** 2,
        );

        if (dist < 5 || positions[i * 3] < -50) {
          // Respawn from Sun direction
          positions[i * 3] = 80 + Math.random() * 40;
          positions[i * 3 + 1] = (Math.random() - 0.5) * 60;
          positions[i * 3 + 2] = 80 + Math.random() * 40;
        }
      }

      radiationGeometry.attributes.position.needsUpdate = true;
    }

    // Animate Sun glow pulsing
    sunMesh.scale.setScalar(1 + Math.sin(time * 2) * 0.02);
  }

  // Update UI
  updateTelemetryUI(satelliteState.telemetry);
  updateFaultUI(satelliteState.faults);
  updateStatsUI(satelliteState);

  controls.update();
  renderer.render(scene, camera);
}

// Handle resize
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// Start
animate();
