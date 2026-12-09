"""
Create report figures and the AGV demo animation from results/*.json.

Outputs (figures/):
  learning_curve.png      validation success rate during DQN / PPO training
  success_rate.png        success rate of A*, Dijkstra, DQN, PPO on both test sets
  efficiency.png          path-length ratio, energy proxy, planner search effort, collisions
  modified_breakdown.png  modified layouts: success when the change blocks the usual route or not
  ablation.png            DRL trained on the base layout vs with layout randomisation
  routes.png              example routes of all four methods on the same tasks
  agv_demo.gif            animated AGV movement, four methods side by side
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")

INK = "#1F2D5A"        # primary text (deck navy)
MUTED = "#6B7280"
GRIDC = "#E5E7EB"
SURFACE = "#FCFCFB"
# Validated categorical palette (adjacent-pair CVD + normal-vision checks pass)
COLORS = {"A*": "#2F6DB5", "Dijkstra": "#2A9D8F", "DQN": "#D9711C", "PPO": "#8B5CC9",
          "DQN (layout-randomised)": "#D9711C", "PPO (layout-randomised)": "#8B5CC9"}
HATCH = {"DQN (layout-randomised)": "///", "PPO (layout-randomised)": "///"}
MAIN = ["A*", "Dijkstra", "DQN", "PPO"]
ABLATION_PAIRS = [("DQN", "DQN (layout-randomised)"), ("PPO", "PPO (layout-randomised)")]
SET_LABELS = {"fixed": "Base layout\n(unseen start–goal pairs)",
              "modified": "Modified layouts\n(never seen in training)"}
TRAIN_TAGS = {"DQN": "dqn_fixed", "PPO": "ppo_fixed",
              "DQN (layout-randomised)": "dqn_random", "PPO (layout-randomised)": "ppo_random"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRIDC, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.titlelocation": "left", "hatch.linewidth": 1.2,
})


def style_axis(ax):
    ax.grid(axis="y", color=GRIDC, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def bar(ax, x, h, w, method):
    hatch = HATCH.get(method)
    if hatch:      # textured variant: white fill, coloured hatch + edge
        return ax.bar(x, h, w, facecolor="white", edgecolor=COLORS[method], hatch=hatch,
                      linewidth=1.4, label=method, zorder=3)
    return ax.bar(x, h, w, color=COLORS[method], label=method, zorder=3)


def grouped_bars(ax, groups, group_labels, methods, value_fn, fmt, ylim=None):
    """groups: list of keys; value_fn(group, method) -> value (nan = skip)."""
    n = len(methods)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, m in enumerate(methods):
        vals = [value_fn(g, m) for g in groups]
        pos = x - 0.4 + width * (i + 0.5)
        bars = bar(ax, pos, vals, width * 0.9, m)
        for b, v in zip(bars, vals):
            if v is not None and not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom",
                        fontsize=9, color=INK)
    ax.set_xticks(x, group_labels)
    if ylim:
        ax.set_ylim(*ylim)
    style_axis(ax)


def pct_axis(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ---------------------------------------------------------------- figures
def fig_learning_curve():
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for label, tag in TRAIN_TAGS.items():
        p = os.path.join(RES, f"{tag}_training.json")
        if not os.path.exists(p):
            continue
        curve = np.array(json.load(open(p))["validation_curve"])
        ls = "--" if label in HATCH else "-"
        ax.plot(curve[:, 0] / 1000, curve[:, 1] * 100, ls, color=COLORS[label], linewidth=2,
                label=label, marker="o" if ls == "-" else None, markersize=3.5)
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Validation success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Learning curves: DQN vs PPO (same environment, reward and budget)")
    ax.text(0, -0.2, "Validation: 100 tasks (50 base-layout training tasks + 50 modified layouts); "
            "separate from the test set. Dashed = trained with layout randomisation.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    style_axis(ax)
    save(fig, "learning_curve.png")


def fig_success(summary, methods):
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sets = ["fixed", "modified"]
    grouped_bars(ax, sets, [SET_LABELS[s] for s in sets], methods,
                 lambda s, m: summary[s][m]["success_rate"], lambda v: f"{v:.0%}", ylim=(0, 1.12))
    pct_axis(ax)
    ax.set_title("Success rate on 100 predefined test episodes per test set")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(methods))
    save(fig, "success_rate.png")


def fig_efficiency(summary, methods):
    sets = ["fixed", "modified"]
    labels = [SET_LABELS[s] for s in sets]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    a = axes[0, 0]
    grouped_bars(a, sets, labels, methods, lambda s, m: summary[s][m].get("path_length_ratio", np.nan),
                 lambda v: f"{v:.2f}")
    a.set_ylim(0, 1.3)
    a.set_title("Path length vs optimal\n(successful episodes, 1.00 = shortest path)")

    a = axes[0, 1]
    n_common = {s: summary[s][methods[0]]["n_common_success"] for s in sets}
    grouped_bars(a, sets, labels, methods, lambda s, m: summary[s][m].get("mean_energy_proxy_common", np.nan),
                 lambda v: f"{v:.1f}")
    a.set_ylim(0, a.get_ylim()[1] * 1.12)
    a.set_title("Energy proxy: steps + 0.5 × turns\n"
                f"(tasks all four methods solved: n = {n_common['fixed']} / {n_common['modified']})")

    a = axes[1, 0]
    planners = [m for m in ("A*", "Dijkstra") if m in methods]
    grouped_bars(a, sets, labels, planners, lambda s, m: summary[s][m]["mean_cells_expanded"],
                 lambda v: f"{v:.1f}")
    a.set_ylim(0, a.get_ylim()[1] * 1.12)
    a.set_title("Planner search effort: cells expanded per task\n(same path found, lower = less work)")
    a.legend(frameon=False, loc="upper left", fontsize=9.5)

    a = axes[1, 1]
    total_coll = sum(summary[s][m]["mean_collisions"] for s in sets for m in methods)
    if total_coll == 0:
        a.axis("off")
        a.set_title("Collision attempts\n(all methods, all 200 test episodes)")
        a.text(0.5, 0.58, "0", ha="center", va="center", fontsize=64, fontweight="bold", color=INK,
               transform=a.transAxes)
        a.text(0.5, 0.28, "No method ever tried to drive into a machine,\nshelf or wall. DRL failures are loops,\n"
               "not crashes.", ha="center", va="center", fontsize=10.5, color=MUTED, transform=a.transAxes)
    else:
        grouped_bars(a, sets, labels, methods, lambda s, m: summary[s][m]["episodes_with_collision"],
                     lambda v: f"{v:.0f}")
        a.set_ylim(0, max(5, a.get_ylim()[1] * 1.15))
        a.set_title("Episodes with a collision attempt\n(out of 100 per test set, lower is better)")
    for a in axes.ravel():
        a.tick_params(axis="x", labelsize=9)
    handles = [Patch(color=COLORS[m], label=m) for m in methods]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=len(methods), bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "efficiency.png")


def fig_breakdown(summary, methods):
    bd = summary["modified_breakdown"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    keys = ["success_route_affected", "success_route_unaffected"]
    labels = [f"Layout change blocks the usual route\n(n = {bd['n_route_affected']})",
              f"Usual route still open\n(n = {bd['n_route_unaffected']})"]
    grouped_bars(ax, keys, labels, methods, lambda k, m: bd[m][k], lambda v: f"{v:.0%}", ylim=(0, 1.12))
    pct_axis(ax)
    ax.set_title("Modified layouts: DRL success depends on whether the change blocks its route")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(methods))
    save(fig, "modified_breakdown.png")


def fig_ablation(summary):
    pairs = [p for p in ABLATION_PAIRS if p[1] in summary["fixed"]]
    if not pairs:
        return
    methods = [m for p in pairs for m in p]
    bd = summary["modified_breakdown"]
    groups = [("fixed", "success_rate"), ("modified", "success_rate"),
              ("aff", "success_route_affected"), ("unaff", "success_route_unaffected")]
    labels = ["Base layout", "Modified layouts\n(all)", "Modified:\nroute blocked", "Modified:\nroute open"]

    def val(g, m):
        key, metric = g
        return summary[key][m][metric] if key in ("fixed", "modified") else bd[m][metric]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    grouped_bars(ax, groups, labels, methods, val, lambda v: f"{v:.0%}", ylim=(0, 1.12))
    pct_axis(ax)
    ax.set_title("Ablation: trained on the base layout (solid) vs with layout randomisation (hatched)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(methods))
    save(fig, "ablation.png")


# ---------------------------------------------------------------- grids
def draw_grid(ax, layout, start, goal):
    layout = np.asarray(layout)
    n = layout.shape[0]
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")
    for r in range(n):
        for c in range(n):
            if layout[r, c]:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="#4B5563", zorder=1))
    for k in range(n + 1):
        ax.axhline(k - 0.5, color=GRIDC, linewidth=0.6, zorder=0)
        ax.axvline(k - 0.5, color=GRIDC, linewidth=0.6, zorder=0)
    ax.scatter([start[1]], [start[0]], s=150, marker="s", color="#16A34A", zorder=5, label="Start")
    ax.scatter([goal[1]], [goal[0]], s=240, marker="*", color="#DC2626", zorder=5, label="Goal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_path(ax, path, color, label=None):
    p = np.array(path, dtype=float)
    ax.plot(p[:, 1], p[:, 0], "-", color=color, linewidth=2.8, zorder=4, label=label, solid_capstyle="round")


def pick_examples(ep, methods):
    """One base-layout task and one modified-layout task that all methods solved,
    plus one modified-layout task where a DRL agent failed (shown for honesty)."""
    rl = [m for m in methods if m not in ("A*", "Dijkstra")]
    out = []
    for set_name, need_fail in [("fixed", False), ("modified", False), ("modified", True)]:
        res = ep["results"][set_name]
        lengths = [len(r["path"]) for r in res["A*"]]
        cands = []
        for i in range(len(lengths)):
            ok = [res[m][i]["success"] for m in rl]
            if (not need_fail and all(ok)) or (need_fail and not all(ok) and any(ok)):
                cands.append(i)
        if not cands and need_fail:
            cands = [i for i in range(len(lengths)) if not all(res[m][i]["success"] for m in rl)]
        if cands:
            out.append((set_name, max(cands, key=lambda i: lengths[i])))
    return out


def fig_routes(ep, methods):
    examples = pick_examples(ep, methods)
    fig, axes = plt.subplots(len(examples), len(methods), figsize=(3.4 * len(methods), 3.7 * len(examples)))
    axes = np.atleast_2d(axes)
    for row, (set_name, i) in enumerate(examples):
        t = ep["tests"][set_name][i]
        for col, m in enumerate(methods):
            ax = axes[row, col]
            r = ep["results"][set_name][m][i]
            draw_grid(ax, t["layout"], t["start"], t["goal"])
            draw_path(ax, r["path"], COLORS[m])
            status = f"{r['steps']} steps ✓" if r["success"] else "FAILED (loop)"
            ax.set_title(f"{m}: {status}", fontsize=10.5, loc="center",
                         color=INK if r["success"] else "#B91C1C")
            if col == 0:
                ax.set_ylabel(f"{'Base' if set_name == 'fixed' else 'Modified'} layout\ntask {i}",
                              fontsize=10.5, color=INK)
                ax.yaxis.label.set_visible(True)
    h = [plt.Line2D([], [], marker="s", ls="", color="#16A34A", markersize=9, label="Start"),
         plt.Line2D([], [], marker="*", ls="", color="#DC2626", markersize=13, label="Goal")]
    fig.legend(handles=h, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "routes.png")


def make_gif(ep, methods):
    examples = pick_examples(ep, methods)
    tasks = []
    for set_name, i in examples:
        t = ep["tests"][set_name][i]
        paths = {m: ep["results"][set_name][m][i]["path"] for m in methods}
        n = min(max(len(p) for p in paths.values()), 41)
        tasks.append((t, paths, n + 6))

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 8.6))
    fig.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.02, wspace=0.08, hspace=0.16)
    timeline = [(k, f) for k, (_, _, n) in enumerate(tasks) for f in range(n)]

    def update(frame):
        k, f = timeline[frame]
        t, paths, _ = tasks[k]
        for ax, m in zip(axes.ravel(), methods):
            ax.clear()
            draw_grid(ax, t["layout"], t["start"], t["goal"])
            path = paths[m]
            shown = min(len(path), 41)           # long failed runs are cut at step 40
            sub = path[:min(f + 1, shown)]
            if len(sub) > 1:
                draw_path(ax, sub, COLORS[m])
            pos = sub[-1]
            ax.scatter([pos[1]], [pos[0]], s=300, marker="o", color=COLORS[m], edgecolor="white",
                       linewidth=2, zorder=6)
            status = ""
            if f >= shown - 1:
                status = " · reached goal" if tuple(path[-1]) == tuple(t["goal"]) else " · stuck → FAILED"
            ax.set_title(f"{m} · step {len(sub) - 1}{status}", fontsize=11.5, loc="center")
        fig.suptitle(f"AGV navigation demo — task {k + 1}/{len(tasks)}", color=INK, fontweight="bold")
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(timeline), interval=220)
    anim.save(os.path.join(FIG, "agv_demo.gif"), writer=animation.PillowWriter(fps=5))
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    fig_learning_curve()
    summary = json.load(open(os.path.join(RES, "summary.json")))
    methods = [m for m in MAIN if m in summary["fixed"]]
    fig_success(summary, methods)
    fig_efficiency(summary, methods)
    fig_breakdown(summary, methods)
    fig_ablation(summary)
    ep = json.load(open(os.path.join(RES, "episodes.json")))
    fig_routes(ep, methods)
    make_gif(ep, methods)
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
