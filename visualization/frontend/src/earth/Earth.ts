/**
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
