/**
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
