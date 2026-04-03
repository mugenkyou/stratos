"""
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
        self.running = True  # Start running immediately
        self.speed = 4.0     # Default to 4x speed for faster simulation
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
        
        # Add small noise for visual variation (simulates sensor noise)
        import random
        for key in ['voltage', 'current_draw', 'cpu_load']:
            telemetry[key] = max(0, min(1, telemetry[key] + random.uniform(-0.01, 0.01)))
        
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
                  f"cpu_load={telemetry['cpu_load']:.3f} "
                  f"voltage={telemetry['voltage']:.3f} "
                  f"faults={sum(faults.values())}")
        
        # Print every step briefly for debugging
        if self.step_count < 10 or self.step_count % 50 == 0:
            active_faults = [k for k,v in faults.items() if v]
            if active_faults:
                print(f"  -> Active faults: {active_faults}")
        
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
        """Manually inject a fault by modifying the environment's internal state.
        
        IMPORTANT: STRATOS recalculates fault flags each step based on thresholds:
        - thermal_fault_flag: temperature > 0.90
        - memory_fault_flag: memory_integrity < 0.15
        - power_fault_flag: battery_level < 0.10
        - seu_flag/latchup_flag: Only from FaultInjector events
        
        So we must damage values PAST these thresholds to make flags persist.
        """
        if self.env is None or self.obs is None:
            return
        
        # Access the internal STRATOS environment
        core_env = self.env.env if hasattr(self.env, 'env') else None
        if core_env is None:
            print(f"Warning: Cannot access core env for fault injection")
            return
        
        # Modify state to EXCEED thresholds so flags persist after step()
        fault_type_upper = fault_type.upper()
        state = core_env._state
        
        if fault_type_upper == "SEU":
            # SEU damages memory - drop below 0.15 threshold
            state.seu_flag = 1
            state.memory_integrity = 0.12  # Below 0.15 threshold → memory_fault persists
            print(f"  SEU: memory_integrity = {state.memory_integrity:.2f} (below 0.15 threshold)")
            
        elif fault_type_upper == "LATCH_UP":
            # Latch-up causes high current and heat
            state.latchup_flag = 1
            state.cpu_load = 0.95
            state.current_draw = 0.90
            state.temperature = 0.92  # Above 0.90 threshold → thermal_fault persists
            state.cpu_temperature = 0.92
            print(f"  LATCH_UP: temperature = {state.temperature:.2f} (above 0.90 threshold)")
            
        elif fault_type_upper == "THERMAL":
            # Thermal runaway - exceed temperature threshold
            state.thermal_fault_flag = 1
            state.temperature = 0.95  # Above 0.90 threshold
            state.cpu_temperature = 0.95
            state.power_temperature = 0.90
            print(f"  THERMAL: temperature = {state.temperature:.2f} (above 0.90 threshold)")
            
        elif fault_type_upper == "MEMORY":
            # Memory corruption - drop below threshold
            state.memory_fault_flag = 1
            state.memory_integrity = 0.08  # Below 0.15 threshold
            print(f"  MEMORY: memory_integrity = {state.memory_integrity:.2f} (below 0.15 threshold)")
            
        elif fault_type_upper == "POWER":
            # Power fault - drain battery below critical
            state.power_fault_flag = 1
            state.battery_level = 0.08  # Below 0.10 threshold
            state.battery_soc = 0.08
            state.voltage = 0.50
            print(f"  POWER: battery_level = {state.battery_level:.2f} (below 0.10 threshold)")
        
        # Update observation array from new state
        obs_dict = core_env._get_observation(state)
        self.obs = np.array([obs_dict[k] for k in OBS_KEYS], dtype=np.float32)
        
        # Log the observation flags
        print(f"✓ Injected {fault_type} fault")
        print(f"  Obs flags: seu={self.obs[7]:.0f} latch={self.obs[8]:.0f} "
              f"therm={self.obs[9]:.0f} mem={self.obs[10]:.0f} pwr={self.obs[11]:.0f}")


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
                # At speed=4, timeout=0.025s = 40 steps/sec
                data = await asyncio.wait_for(
                    websocket.receive_json(),
                    timeout=0.05 / sim.speed  # Much faster!
                )
                
                # Handle commands
                if data.get("action") == "reset":
                    state = sim.reset(data.get("profile", "medium"))
                    await websocket.send_json(state)
                elif data.get("action") == "inject_fault":
                    fault_type = data.get("fault_type", "SEU")
                    sim.inject_fault(fault_type)
                    # Send immediate state update with fault injection event
                    state = sim._get_state()
                    state["action"] = -1  # special: fault injected
                    state["action_name"] = f"⚡ {fault_type} INJECTED"
                    state["reason"] = "manual_injection"
                    state["reward"] = 0
                    await websocket.send_json(state)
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
                    
                    # If there's an active fault being resolved, add a small delay
                    # so the user can see the recovery action
                    has_fault = any(state.get("faults", {}).values())
                    action_name = state.get("action_name", "")
                    if has_fault and action_name != "NO_ACTION":
                        await asyncio.sleep(0.3)  # Visible delay for recovery actions
                    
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
