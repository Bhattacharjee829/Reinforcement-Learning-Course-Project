"""plot_results.py — generate all paper figures from training logs."""

import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FIG = "results/figures"
os.makedirs(FIG, exist_ok=True)


def load_csv(path):
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                data.setdefault(k, []).append(float(v))
    return data


def smooth(arr, w=50):
    return np.convolve(arr, np.ones(w)/w, mode="valid")


def plot_learning_curves(logs: dict, w=50):
    """logs = {method_name: log_dict}"""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = ["#2196F3","#F44336","#4CAF50","#FF9800"]
    for i, (name, log) in enumerate(logs.items()):
        s = smooth(log["return"], w)
        ax.plot(np.arange(len(s)), s, color=colors[i%4], label=name, lw=2)
    ax.set_xlabel("Episode"); ax.set_ylabel("Return (smoothed)")
    ax.set_title("Learning Curves"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(f"{FIG}/learning_curves.png", dpi=130); plt.close(fig)
    print(f"  → {FIG}/learning_curves.png")


def plot_success_collision(logs: dict, w=100):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#2196F3","#F44336","#4CAF50","#FF9800"]
    for i, (name, log) in enumerate(logs.items()):
        c  = colors[i%4]
        sr = smooth(log["success"],   w) * 100
        cr = smooth(log["collision"], w) * 100
        a1.plot(np.arange(len(sr)), sr, color=c, label=name, lw=2)
        a2.plot(np.arange(len(cr)), cr, color=c, label=name, lw=2)
    for ax, title, ylabel in [(a1,"Success Rate","SR (%)"), (a2,"Collision Rate","CR (%)")]:
        ax.set_title(title); ax.set_xlabel("Episode"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(f"{FIG}/success_collision.png", dpi=130); plt.close(fig)
    print(f"  → {FIG}/success_collision.png")


def plot_metrics_bar(results: dict):
    """
    results = {method: {metric: (mean, std)}}
    metrics shown: success_rate, collision_rate, avg_pq, avg_low_info
    """
    metrics = ["success_rate","collision_rate","avg_pq","avg_low_info"]
    labels  = ["Success Rate","Collision Rate","Avg PQ","Low-Info Visits"]
    methods = list(results.keys())
    colors  = ["#2196F3","#F44336","#4CAF50","#FF9800"]
    x, w    = np.arange(len(metrics)), 0.8/len(methods)

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, method in enumerate(methods):
        means = [results[method][m][0] for m in metrics]
        stds  = [results[method][m][1] for m in metrics]
        off   = (i - len(methods)/2 + 0.5) * w
        ax.bar(x+off, means, w, yerr=stds, label=method,
               color=colors[i%4], capsize=4, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.legend(); ax.set_title("Method Comparison"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(f"{FIG}/metrics_comparison.png", dpi=130); plt.close(fig)
    print(f"  → {FIG}/metrics_comparison.png")


def plot_trajectory(world, traj, title="Trajectory", fname="traj.png"):
    """traj = list of (x, y, zone_str) tuples."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(0, world.width); ax.set_ylim(0, world.height)
    ax.set_aspect("equal"); ax.set_title(title)

    zone_fc = {"low_info": "#ffcccc", "high_info": "#ccffcc"}
    for zkey, zlist in [("low_info", world.low_info_zones), ("high_info", world.high_info_zones)]:
        for (x0, y0, x1, y1) in zlist:
            ax.add_patch(patches.Rectangle((x0,y0), x1-x0, y1-y0,
                         fc=zone_fc[zkey], ec="none", alpha=0.5))
    for (x0, y0, x1, y1) in world.obstacles:
        ax.add_patch(patches.Rectangle((x0,y0), x1-x0, y1-y0, fc="dimgray"))

    seg_color = {"high_info":"#00AA00","low_info":"#CC0000","free":"#2196F3","obstacle":"#000000"}
    xs = [t[0] for t in traj]; ys = [t[1] for t in traj]; zs = [t[2] for t in traj]
    for i in range(len(xs)-1):
        ax.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]], color=seg_color.get(zs[i],"gray"), lw=2)

    ax.plot(xs[0], ys[0], "g^", ms=12, zorder=9, label="Start")
    gx, gy = world.goal
    ax.plot(gx, gy, "y*", ms=16, zorder=9, label="Goal")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    fig.savefig(f"{FIG}/{fname}", dpi=130); plt.close(fig)
    print(f"  → {FIG}/{fname}")


def plot_saliency(agent, obs, fname="saliency.png"):
    """Perturbation saliency: which obs dims affect Q the most."""
    import torch
    obs_names = ["x","y","vx","vy","battery","pq",
                 "lidar0","lidar1","lidar2","lidar3","lidar4","lidar5","lidar6","lidar7",
                 "rel_gx","rel_gy","dist"]
    t0  = torch.FloatTensor(obs).unsqueeze(0).to(agent.device)
    with torch.no_grad():
        base = agent.online(t0).max().item()

    sal = np.zeros(len(obs))
    for i in range(len(obs)):
        diffs = []
        for _ in range(50):
            p = obs.copy(); p[i] += np.random.normal(0, 0.1)
            t = torch.FloatTensor(p).unsqueeze(0).to(agent.device)
            with torch.no_grad():
                diffs.append(abs(agent.online(t).max().item() - base))
        sal[i] = np.mean(diffs)
    sal /= sal.sum() + 1e-8

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(obs_names[:len(sal)], sal, color="#2196F3", alpha=0.85)
    ax.set_ylabel("Normalized Saliency"); ax.set_title("DQN Observation Saliency")
    ax.set_xticklabels(obs_names[:len(sal)], rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(f"{FIG}/{fname}", dpi=130); plt.close(fig)
    print(f"  → {FIG}/{fname}")
