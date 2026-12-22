"""Contracts shared by every interface: actions, observations, rewards, checkpoints."""

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from stratos.contracts import (
    ACTION_NAMES,
    OBS_V1,
    PRIVILEGED_V1,
    CheckpointSpec,
    ContractError,
    InvalidActionError,
)
from stratos.controllers import make_controller
from stratos.controllers.llm import MockBackend
from stratos.environment.actions import ActionProcessor
from stratos.environment.fault_injection import FaultInjector, FaultType, get_profile
from stratos.environment.gym_env import StratosGymEnv
from stratos.environment.state_model import SubsystemState, resolve_physics
from stratos.interface.llm_interface import parse_command, render_observation

MODELS = Path(__file__).parents[1] / "models"


def gym_env(**kw):
    return StratosGymEnv(fault_injector=FaultInjector(get_profile(kw.pop("profile", "storm"))),
                         max_steps=kw.pop("max_steps", 200), **kw)


def rollout(env, actions, seed=3):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    rewards = []
    for a in actions:
        obs, r, term, trunc, _ = env.step(a)
        out.append(obs)
        rewards.append(r)
        if term or trunc:
            break
    return np.array(out), np.array(rewards)


# --- actions ----------------------------------------------------------------

def test_action_ids_are_fixed():
    assert ACTION_NAMES == ("no_action", "reset", "memory_scrub", "load_shedding", "power_cycle",
                            "thermal_throttle", "isolate", "diagnose")


@pytest.mark.parametrize("action", range(8))
def test_actions_keep_unrelated_state(action):
    """Load shedding and throttling used to rebuild the state and reset other fields."""
    state = SubsystemState(voltage=0.61, memory_integrity=0.42, battery_soc=0.37, power_temperature=0.66,
                           seu_flag=1, recent_fault_count=0.3)
    after, _ = ActionProcessor.apply(action, state, step=1)
    fields = ["memory_integrity", "seu_flag", "recent_fault_count", "power_temperature"]
    if action != 6:    # isolating without a severe fault costs 0.10 of battery_soc by design
        fields.append("battery_soc")
    for name in fields:
        assert getattr(after, name) == getattr(state, name), name


@pytest.mark.parametrize("bad", [8, -1, 2.7, "warp", None, True, np.nan])
def test_invalid_action_leaves_the_episode_unchanged(bad):
    env = gym_env()
    env.reset(seed=1)
    env.step(0)
    before = env.core.state.as_dict()
    if bad is None:    # the core treats None as "no action" for its own run() helper
        with pytest.raises((ContractError, TypeError)):
            from stratos.contracts import validate_action
            validate_action(bad)
        return
    with pytest.raises(InvalidActionError):
        env.step(bad)
    assert env.core.state.as_dict() == before and env.core.step_count == 1


# --- observations -----------------------------------------------------------

@pytest.mark.parametrize("track,contract", [("telemetry", OBS_V1), ("privileged", PRIVILEGED_V1)])
def test_observation_space_matches_its_contract(track, contract):
    env = gym_env(track=track)
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (contract.dim,)
    assert info["obs_contract"] == contract.name
    assert env.observation_space.contains(obs)


def test_telemetry_info_has_no_hidden_state():
    env = gym_env()
    env.reset(seed=0)
    *_, info = env.step(7)
    assert not {"fault_event", "fault_type", "fault_subsystem", "fault_severity_level"} & info.keys()


def test_same_seed_same_episode_and_different_seeds_differ():
    actions = [0, 3, 2, 7, 5] * 20
    a, ra = rollout(gym_env(), actions, seed=5)
    b, rb = rollout(gym_env(), actions, seed=5)
    c, _ = rollout(gym_env(), actions, seed=6)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ra, rb)
    assert not np.array_equal(a, c)


# --- physics presets --------------------------------------------------------

def test_memory_presets_are_named_and_differ():
    classic, default = resolve_physics("classic_v1"), resolve_physics("default_v1")
    assert (classic.eta_memory_damage, classic.mu_memory_repair) != (
        default.eta_memory_damage, default.mu_memory_repair)
    assert {(p.eta_memory_damage, p.mu_memory_repair) for p in (classic, default)} == {(0.08, 0.20), (0.01, 0.50)}
    with pytest.raises(ValueError):
        resolve_physics("easier")


def test_radiation_profiles_are_ordered():
    from stratos.environment.fault_injection import FaultSchedule
    counts = [sum(len(FaultSchedule.generate(get_profile(p), s, 1000).events) for s in range(5))
              for p in ("low", "medium", "high", "storm")]
    assert counts == sorted(counts) and counts[0] < counts[-1]


# --- Gymnasium and OpenEnv --------------------------------------------------

@pytest.mark.parametrize("reward", ["v1", "v2", "v3"])
def test_gym_and_openenv_agree(reward):
    pytest.importorskip("openenv")
    from stratos.interface.models import StratosAction
    from stratos.interface.openenv_wrapper import StratosOpenEnv
    gym, wrapped = gym_env(reward_version=reward), StratosOpenEnv(gym_env(reward_version=reward))
    obs, _ = gym.reset(seed=4)
    message = wrapped.reset(seed=4)
    for i in range(60):
        np.testing.assert_allclose(obs, [getattr(message, n) for n in OBS_V1.names], rtol=1e-6)
        action = i % 8
        obs, r, term, trunc, _ = gym.step(action)
        message = wrapped.step(StratosAction(command=ACTION_NAMES[action]))
        assert message.reward == pytest.approx(r) and message.done == (term or trunc)
        assert "flag" not in message.model_dump_json() and "reward_uptime" not in message.model_dump_json()
        if message.done:
            break


def test_openenv_server_and_client():
    pytest.importorskip("openenv")
    import uvicorn

    from stratos.interface.client import StratosEnvClient
    from stratos.interface.models import StratosAction
    from stratos.server.app import app
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    try:
        with StratosEnvClient(base_url=f"http://127.0.0.1:{port}").sync() as client:
            first = client.reset(seed=9)
            result = client.step(StratosAction(command="diagnose"))
            assert result.observation.diagnosis["top_fault"]
            assert client.state().step_count == 1
            assert client.reset(seed=9).observation.voltage == first.observation.voltage
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_openenv_refuses_the_privileged_track():
    pytest.importorskip("openenv")
    from stratos.interface.openenv_wrapper import StratosOpenEnv
    with pytest.raises(ValueError):
        StratosOpenEnv(gym_env(track="privileged"))


# --- checkpoints ------------------------------------------------------------

@pytest.fixture(scope="module")
def ppo_checkpoint(tmp_path_factory):
    """A real, short PPO training run on the telemetry track."""
    sb3 = pytest.importorskip("stable_baselines3")
    path = tmp_path_factory.mktemp("ppo") / "model"
    env = gym_env(max_steps=50)
    model = sb3.PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=1, seed=0, device="cpu")
    model.learn(128)
    model.save(path)
    CheckpointSpec(obs_contract=OBS_V1.name, track="telemetry", obs_dim=OBS_V1.dim,
                   action_contract="action_v1", n_actions=8, architecture="ppo-mlp").save(path)
    return path


def test_ppo_trains_saves_and_loads(ppo_checkpoint):
    agent = make_controller(f"ppo:{ppo_checkpoint}")
    env = gym_env()
    obs, _ = env.reset(seed=0)
    assert 0 <= agent.act(obs, {"step": 0, "diagnosis": None}) < 8


def test_checkpoint_without_a_contract_is_rejected(ppo_checkpoint, tmp_path):
    import shutil
    shutil.copy(f"{ppo_checkpoint}.zip", tmp_path / "bare.zip")
    with pytest.raises(ContractError, match="contract"):
        make_controller(f"ppo:{tmp_path / 'bare'}")


def test_historical_ppo_needs_the_legacy_loader():
    pytest.importorskip("stable_baselines3")
    path = MODELS / "fdir_standard_seed42.zip"
    with pytest.raises(ContractError, match="13-field"):
        make_controller(f"ppo:{path}")
    agent = make_controller(f"ppo_legacy:{path}")
    assert agent.track == "privileged"
    env = gym_env(track="privileged")
    obs, _ = env.reset(seed=0)
    assert 0 <= agent.act(obs, {"step": 0, "diagnosis": None}) < 7


# --- causal -----------------------------------------------------------------

@pytest.fixture(scope="module")
def causal_policy(tmp_path_factory):
    pytest.importorskip("causallearn")
    from stratos.causal.collect_telemetry import collect
    from stratos.causal.dag_discovery import CausalDAGLearner
    from stratos.causal.scm import PureCausalPolicy, StructuralCausalModel
    from stratos.contracts import PRIVILEGED_V1
    OBS_KEYS = PRIVILEGED_V1.names
    out = tmp_path_factory.mktemp("causal")
    df, limits = collect(1500, out / "t.parquet", seed=0, single_profile="high", track="telemetry",
                         physics="default_v1", profile_set="rebalanced_v2")
    learner = CausalDAGLearner(alpha=0.05)
    learner.fit(str(out / "t.parquet"))
    scm = StructuralCausalModel(learner.dag, learner.origin)
    scm.fit(df[list(OBS_KEYS)].to_numpy(np.float32))
    PureCausalPolicy(scm, "telemetry", limits).save(out / "p.json")
    return out / "p.json"


def test_causal_policy_trains_and_reloads(causal_policy):
    a, b = (make_controller(f"causal_sensor:{causal_policy}") for _ in range(2))
    env = gym_env()
    for controller in (a, b):
        controller.reset(0)
    obs, _ = env.reset(seed=0)
    for step in range(20):
        info = {"step": step, "diagnosis": None}
        action = a.act(obs, info)
        assert action == b.act(obs, info)
        obs, *_ = env.step(action)
    assert a.describe()["graph_origin"] in ("learned", "expert")


def test_tracks_cannot_be_mixed(causal_policy):
    with pytest.raises(ContractError):
        make_controller(f"causal:{causal_policy}")
    with pytest.raises(ContractError):
        make_controller(f"causal_sensor:{MODELS / 'causal/causal_policy_final.pkl'}")


def test_historical_causal_policies_load():
    for path in sorted((MODELS / "causal").glob("causal_policy_*.pkl")):
        assert make_controller(f"causal:{path}").track == "privileged"


# --- language models --------------------------------------------------------

def test_prompt_never_contains_the_truth():
    """The prompt must be the same whether or not a hidden flag is set."""
    env = gym_env(profile="low")
    obs, _ = env.reset(seed=0)
    clean = render_observation(obs)
    env.core.state.latchup_flag = 1
    assert render_observation(obs) == clean
    assert "flag" not in clean.lower()


def test_commands_are_parsed_or_refused():
    assert parse_command("I will run memory_scrub now") == "memory_scrub"
    assert parse_command("no idea") is None


def test_model_errors_are_counted_not_hidden():
    def fail(prompt):
        raise TimeoutError
    controller = make_controller("llm", backend=MockBackend(fail))
    env = gym_env()
    obs, _ = env.reset(seed=0)
    controller.reset(0)
    assert controller.act(obs, {"step": 0, "diagnosis": None}) == "no_action"
    assert controller.decision["error"] == "TimeoutError"
    assert controller.describe()["model"] == "mock"


@pytest.mark.parametrize("failure, error, requests", [("500", "InternalServerError", 2), ("slow", "APITimeoutError", 1)])
def test_a_failing_model_server_is_retried_and_timed_out(failure, error, requests):
    pytest.importorskip("openai")
    seen, release = [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            if failure == "slow":
                release.wait(10)
            self.send_response(500)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        controller = make_controller("llm", backend="openai", model="m", timeout_s=1, max_retries=requests - 1,
                                     base_url=f"http://127.0.0.1:{server.server_port}/v1")
        controller.reset(0)
        obs, _ = gym_env().reset(seed=0)
        start = time.monotonic()
        assert controller.act(obs, {"step": 0, "diagnosis": None}) == "no_action"
        assert controller.decision["error"] == error and len(seen) == requests
        assert time.monotonic() - start < 8
    finally:
        release.set()
        server.shutdown()
        server.server_close()


def test_a_manifest_cannot_send_the_key_to_an_unknown_server(monkeypatch):
    pytest.importorskip("openai")
    url = "https://models.example.org/v1"
    monkeypatch.setenv("SOME_API_KEY", "secret")
    settings = {"backend": "openai", "model": "m", "base_url": url, "api_key_env": "SOME_API_KEY"}
    for bad in (url, url.replace("models", "localhost"), "https://localhost@models.example.org/v1"):
        with pytest.raises(ValueError, match="STRATOS_LLM_URLS"):
            make_controller("llm", **{**settings, "base_url": bad})
    monkeypatch.setenv("STRATOS_LLM_URLS", url)
    make_controller("llm", **settings)


# --- diagnosis --------------------------------------------------------------

def test_diagnosis_noise_controls_corruption():
    def corrupted(noise):
        env = gym_env(diagnosis_noise=noise, max_steps=400)
        env.reset(seed=0)
        count = 0
        for _ in range(100):
            env.step(7)
            count += len(env.core.last_diagnosis["truth"]["corrupted"])
        return count / 500
    assert corrupted(0.0) == 0.0 and corrupted(1.0) == 1.0
    assert corrupted(0.2) == pytest.approx(0.2, abs=0.06)


def test_forced_fault_uses_the_engine():
    env = gym_env(profile="low")
    env.reset(seed=0)
    env.core.injector.force(FaultType.LATCH_UP, 3)
    env.step(0)
    assert [(e.fault_type, e.severity_level) for e in env.core.events_at(1)] == [(FaultType.LATCH_UP, 3)]
