"""Biểu đồ cho báo cáo Day 25 nhánh Robot (bonus trình bày).

Chỉ đọc results/matrix.csv và results/phase.csv do run_all.py sinh ra; không chạy lại thí nghiệm.
Chạy từ src/robot/:  python figures/plot.py   (cần matplotlib, chỉ dùng cho bước vẽ)
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # categorical slots 1-4, fixed order
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titlecolor": INK})


def read(name):
    with open(RES / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def phase_heatmap(rows):
    lds = sorted({float(r["lookahead"]) for r in rows})
    ws = sorted({float(r["width"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True, constrained_layout=True)
    for ax, src, title in zip(axes, ("centerline", "astar"), ("Bám tâm hành lang", "Bám đường A* (bonus --astar)")):
        grid = np.zeros((len(ws), len(lds)))
        for r in rows:
            if r["split"] == "tuning" and r["path_source"] == src:
                grid[ws.index(float(r["width"])), lds.index(float(r["lookahead"]))] += int(r["success"])
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=5, origin="lower", aspect="auto")
        for i in range(len(ws)):
            for j in range(len(lds)):
                ax.text(j, i, f"{int(grid[i, j])}", ha="center", va="center", fontsize=8,
                        color="white" if grid[i, j] >= 3 else INK)
        # model boundary from experiment B: l_d_max ≈ W - 0.2 m (between the last 5/5 cell and the next one)
        x = [lds.index(round(w - 0.2, 1)) + 0.5 if round(w - 0.2, 1) in lds else len(lds) - 0.5 for w in ws]
        if src == "centerline":
            ax.step(x, range(len(ws)), where="mid", color=INK, lw=1.2, ls="--")
        ax.set_xticks(range(len(lds)), [f"{v:.1f}" for v in lds])
        ax.set_yticks(range(len(ws)), [f"{v:.1f}" for v in ws])
        ax.set_xlabel("khoảng nhìn trước l_d (m)")
        ax.set_title(title)
    axes[0].set_ylabel("bề rộng hành lang W (m)")
    fig.colorbar(im, ax=axes, label="số lượt tới đích / 5", shrink=0.9)
    fig.suptitle("TN B · số lượt tới đích theo W × l_d (5 seed tuning, v_ref 0,6 m/s); "
                 "nét đứt (trái): l_d = W − 0,2 m", fontsize=9, color=INK2)
    fig.savefig(HERE / "phase_heatmap.png", dpi=130)
    plt.close(fig)


def corner_cut(rows):
    """Median cte_max on the widest corridor (no collisions) = how far pure pursuit cuts a corner."""
    lds = sorted({float(r["lookahead"]) for r in rows})
    wide = [r for r in rows if r["split"] == "tuning" and r["path_source"] == "centerline" and float(r["width"]) == 1.6]
    med = [np.median([float(r["cte_max"]) for r in wide if float(r["lookahead"]) == ld]) for ld in lds]
    fig, ax = plt.subplots(figsize=(5.6, 3.6), constrained_layout=True)
    for w in (0.6, 0.8, 1.0, 1.2, 1.4):
        ax.axhline(w / 2 - 0.2, color=INK2, lw=0.8, ls=":")
        ax.text(1.47, w / 2 - 0.2 + 0.008, f"W = {w:.1f} m", va="bottom", fontsize=7.5, color=INK2)
    ax.plot(lds, med, color=SERIES[0], lw=2, marker="o", ms=5)
    ax.set_xlim(0.15, 1.75)
    ax.set_ylim(0, 0.62)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlabel("khoảng nhìn trước l_d (m)")
    ax.set_ylabel("lệch tâm lớn nhất cte_max (m)")
    ax.set_title("Độ cắt góc của pure pursuit (trung vị cte_max, W = 1,6 m, 5 seed)\n"
                 "đường chấm: biên lệch cho phép W/2 − 0,2 m", fontsize=9)
    fig.savefig(HERE / "corner_cut.png", dpi=130)
    plt.close(fig)


def matrix_clearance(rows):
    planners = ["astar", "astar_smooth", "rrtstar", "rrtstar_smooth"]
    lds = sorted({float(r["lookahead"]) for r in rows})
    tun = [r for r in rows if r["split"] == "tuning"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    width = 0.2
    for k, p in enumerate(planners):
        vals, succ = [], []
        for ld in lds:
            rs = [r for r in tun if r["planner"] == p and float(r["lookahead"]) == ld]
            vals.append(min(float(r["min_clearance"]) for r in rs))
            succ.append(sum(int(r["success"]) for r in rs))
        x = np.arange(len(lds)) + (k - 1.5) * width
        ax.bar(x, vals, width * 0.9, color=SERIES[k], label=p)
        for xi, v, s in zip(x, vals, succ):
            ax.text(xi, v + (0.003 if v >= 0 else -0.003), f"{s}/5", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=6.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(lds)), [f"{v:.1f}" for v in lds])
    ax.set_xlabel("khoảng nhìn trước l_d (m)")
    ax.set_ylabel("khoảng hở nhỏ nhất (m)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylim(-0.03, 0.105)
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center")
    ax.set_title("TN A · khoảng hở nhỏ nhất trên 5 phòng tuning, v_ref 0,6 m/s\n"
                 "nhãn: số lượt tới đích / 5; < 0 m là va chạm", fontsize=9)
    fig.savefig(HERE / "matrix_clearance.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    phase = read("phase")
    phase_heatmap(phase)
    corner_cut(phase)
    matrix_clearance(read("matrix"))
    print("đã ghi", ", ".join(p.name for p in sorted(HERE.glob("*.png"))))
