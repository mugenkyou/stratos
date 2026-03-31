
from stratos.research.dataset.trajectory_logger import DatasetBuilder
import pickle



def generate_telemetry_dataset(env, policy, n_episodes=100, out_prefix="telemetry_causal_rl"):
    builder = DatasetBuilder(env)
    df = builder.collect(
        n_episodes=n_episodes,
        policy=policy,
        policy_name="causal_rl"
    )
    # Save as CSV
    df.to_csv(f"{out_prefix}.csv", index=False)
    # Save as Pickle
    with open(f"{out_prefix}.pkl", "wb") as f:
        pickle.dump(df, f)
    print(f"Telemetry dataset saved as {out_prefix}.csv and {out_prefix}.pkl")


if __name__ == "__main__":
    from stratos.environment import StratosGymEnv
    from stratos.research.policies import heuristic_policy

    env = StratosGymEnv()
    policy = heuristic_policy

    generate_telemetry_dataset(env, policy, n_episodes=100, out_prefix="telemetry_causal_rl")

