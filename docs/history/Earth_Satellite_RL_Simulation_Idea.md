> **Historical document.** It describes the project before STRATOS and TITAN were
> combined, and is kept as a record. Paths, action counts and results may not match
> the current code. See [the history index](README.md) and the [main README](../../README.md).

# Earth-Satellite RL Simulation: Vision & Suggestions

## Project Vision
- **Goal:** Build a visually realistic Earth simulation (with textures, lighting, shaders) and a satellite that orbits Earth, experiencing and solving real-time faults using your pure causal RL agent.
- **Features:**
  - High-quality 3D graphics for Earth and satellite (textures, shaders, lighting).
  - Satellite model with subsystems matching your RL environment (power, thermal, comms, etc.).
  - Fault injection and recovery in real time, visualized as events on the satellite.
  - Use real or simulated telemetry data to drive the simulation and RL agent.
  - The RL agent runs “onboard” the satellite, making decisions as it orbits.

## Technical Suggestions

### 1. Graphics & Simulation Engine
- **Use a Game Engine:** Unity (C#) or Unreal Engine (C++) are best for high-fidelity graphics, real-time simulation, and shader support.
- **Alternative:** For Python, use Panda3D, Godot (with GDScript or C#), or PyOpenGL for custom rendering (but this is much more work).

### 2. Earth & Satellite Models
- **Earth:** Use NASA Blue Marble textures or similar for realistic Earth rendering. Add shaders for atmosphere, clouds, and day/night cycles.
- **Satellite:** Model the satellite in Blender or similar, import into your engine. Animate solar panels, antennas, etc.

### 3. RL Integration
- **Agent:** Integrate your pure causal RL agent as a Python backend (using sockets, REST API, or direct embedding if the engine supports Python).
- **Faults:** Inject faults as events (e.g., solar flares, radiation belts) as the satellite orbits. Visualize subsystem status (color, overlays, etc.).
- **Telemetry:** Use your telemetry_causal_rl.csv to replay or simulate real data, or generate new data in real time.

### 4. Realism & Interactivity
- **Orbit Mechanics:** Use simple orbital physics for satellite movement (can use libraries or engine physics).
- **User Interaction:** Allow users to view subsystem status, inject custom faults, or watch the RL agent respond.

### 5. Educational/Research Value
- **Visualization:** This will make your RL work much more accessible and impressive for demos, reviews, or outreach.
- **Testing:** You can test new RL policies, visualize their behavior, and debug with real-time feedback.

## Challenges
- **Graphics programming and engine learning curve (if new to Unity/Unreal).**
- **Integrating Python RL with a C#/C++ engine (but possible with APIs or plugins).**
- **Performance: Real-time RL inference and simulation may need optimization.**

## My Opinion
- This is a fantastic way to showcase your RL research and make it interactive and visually appealing.
- Start with a simple prototype: get a satellite orbiting a textured Earth, then add RL-driven fault recovery.
- Use your telemetry data for both realism and validation.
- If you want to keep everything in Python, graphics will be less advanced, but you can still make a good demo with Panda3D or PyOpenGL.

---

*If you want a step-by-step plan or a tech stack recommendation, let me know your preferred language/engine and I’ll help you get started!*
