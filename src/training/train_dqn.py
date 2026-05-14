"""train_dqn.py — DQN training loop with CSV logging and checkpoints."""

import os, csv, time, shutil, argparse, yaml, numpy as np
from src.envs.drone_continuous_env import DroneContinuousEnv
from src.envs.world_config import WorldConfig
from src.agents.dqn_agent import DQNAgent


def train(cfg: dict, run: str = "run0"):
    np.random.seed(cfg.get("seed", 42))

    ec, ac, tc = cfg["env"], cfg["agent"], cfg["training"]
    world = WorldConfig()
    env   = DroneContinuousEnv(
        world=world, max_steps=ec.get("max_steps", 500),
        r_high=ec.get("r_high", 2.0), r_low=ec.get("r_low", -1.5),
        r_energy=ec.get("r_energy", -0.1),
    )
    agent = DQNAgent(
        obs_dim=DroneContinuousEnv.OBS_DIM, n_actions=DroneContinuousEnv.N_ACTIONS,
        hidden=ac.get("hidden", [256, 256, 128]), lr=ac.get("lr", 3e-4),
        gamma=ac.get("gamma", 0.99),
        eps_start=ac.get("eps_start", 1.0), eps_end=ac.get("eps_end", 0.05),
        eps_decay=ac.get("eps_decay", 0.999),
        buffer_size=ac.get("buffer_size", 100_000), batch_size=ac.get("batch_size", 128),
        target_update=ac.get("target_update", 500),
        warmup_steps=ac.get("warmup_steps", 2000),
    )

    n_ep    = tc.get("n_episodes", 6000)
    log_f   = tc.get("log_freq", 100)
    save_f  = tc.get("save_freq", 500)
    ck_dir  = f"checkpoints/{run}"
    log_dir = f"logs/{run}"
    os.makedirs(ck_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    if args_config := cfg.get("_config_path"):
        shutil.copy(args_config, os.path.join(ck_dir, "config_used.yaml"))

    returns, successes, collisions, pq_avgs, li_visits, energies = [], [], [], [], [], []

    t0 = time.time()
    best_sr = 0.0

    with open(f"{log_dir}/train.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ep","return","success","collision","avg_pq","low_info_visits","energy","eps"])

        for ep in range(1, n_ep+1):
            obs, _  = env.reset()
            done    = trunc = False
            ep_ret  = 0.0
            pq_sum  = 0
            li_cnt  = 0
            success = collision = False

            while not (done or trunc):
                a = agent.select_action(obs, explore=True)
                nobs, r, done, trunc, info = env.step(a)
                agent.update(obs, a, r, nobs, done or trunc)
                ep_ret += r
                pq_sum += info.get("pq", 0.5)
                if info["zone"] == "low_info":      li_cnt += 1
                if done and not info["collision"]:  success = True
                if info["collision"]:               collision = True
                obs = nobs

            # ── decay epsilon ONCE per episode ──────────────────────────
            agent.decay_epsilon()

            steps  = env.steps
            avg_pq = pq_sum / max(steps, 1)
            energy = 1.0 - info["battery"]

            returns.append(ep_ret);    successes.append(int(success))
            collisions.append(int(collision)); pq_avgs.append(avg_pq)
            li_visits.append(li_cnt);  energies.append(energy)

            w.writerow([ep, round(ep_ret,2), int(success), int(collision),
                        round(avg_pq,4), li_cnt, round(energy,4), round(agent.eps,4)])

            if ep % log_f == 0:
                window = min(log_f, ep)
                sr  = np.mean(successes[-window:]) * 100
                cr  = np.mean(collisions[-window:]) * 100
                ret = np.mean(returns[-window:])
                elapsed = (time.time() - t0) / 60
                print(f"  ep {ep:5d}/{n_ep} | ret={ret:8.1f} | SR={sr:5.1f}% "
                      f"| CR={cr:5.1f}% | ε={agent.eps:.3f} | {elapsed:.1f}min")

                # save best model
                if sr > best_sr and ep >= 500:
                    best_sr = sr
                    agent.save(f"{ck_dir}/best.pt")
                    print(f"    ★ New best SR={best_sr:.1f}% — saved best.pt")

            if ep % save_f == 0:
                agent.save(f"{ck_dir}/ep{ep}.pt")

    agent.save(f"{ck_dir}/final.pt")
    overall_sr = np.mean(successes[-500:]) * 100
    overall_cr = np.mean(collisions[-500:]) * 100
    print(f"\n  Done. Last-500 SR={overall_sr:.1f}%  CR={overall_cr:.1f}%")
    print(f"  logs → {log_dir}/train.csv  |  model → {ck_dir}/final.pt")
    return agent, {"returns": returns, "successes": successes,
                   "collisions": collisions, "pq": pq_avgs,
                   "low_info": li_visits, "energy": energies}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dqn_config.yaml")
    ap.add_argument("--run",    default="perception_dqn")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = args.config
    train(cfg, args.run)