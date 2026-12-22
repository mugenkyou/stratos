"""
Record a telemetry dataset in the current folder:

    python training/generate_telemetry_dataset.py

The historical one is data/telemetry_causal_rl.csv.
"""

import pickle

from stratos.research.dataset.trajectory_logger import DatasetBuilder


def generate_telemetry_dataset(env, policy, n_episodes=100, out_prefix="telemetry_new"):
    builder = DatasetBuilder(env)
    df = builder.collect(
        n_episodes=n_episodes,
        policy=policy,
        policy_name=policy.__name__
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

    env = StratosGymEnv(track="privileged")
    policy = heuristic_policy

    generate_telemetry_dataset(env, policy, n_episodes=100, out_prefix="telemetry_new")

