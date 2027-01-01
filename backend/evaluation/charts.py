"""Charts of the classic vs agentic comparison, drawn from results.json and scores.json (no LLM).

    python backend/evaluation/charts.py      writes docs/charts/*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluation.compare import EXPERIMENTS, QUESTIONS, RESULTS, load, summarize

OUT = HERE.parents[1] / "docs" / "charts"
COLORS = {"classic": "#257de0", "agent": "#f47230"}  # one color per system, in every chart
NAMES = {"classic": "Classic RAG", "agent": "Agentic RAG"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": INK, "ytick.color": MUTED, "figure.facecolor": "white"})


def grouped_bars(ax, groups: list[str], values: dict[str, list[float]], fmt: str, top: float) -> None:
    """Two bars per group, value above each bar."""
    width = 0.32
    for shift, system in ((-0.5, "classic"), (0.5, "agent")):
        xs = [i + shift * (width + 0.03) for i in range(len(groups))]
        ax.bar(xs, values[system], width, color=COLORS[system], label=NAMES[system], zorder=2)
        for x, v in zip(xs, values[system]):
            ax.text(x, v + top * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, top)
    ax.set_yticks([])
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def finish(fig, title: str, name: str, note: str) -> None:
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.02, y=0.98, ha="left", fontsize=12.5, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.92), ncol=2, frameon=False)
    fig.text(0.02, 0.02, note, color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    print(OUT / name)


def main() -> None:
    tables = {}
    for exp, (_, systems) in EXPERIMENTS.items():
        t = summarize(exp)
        tables[exp] = {"classic": t[systems[0]], "agent": t[systems[1]]}
    n = {e: tables[e]["classic"]["questions"] for e in tables}
    groups = [f"A. Documents only\n({n['A']} questions)", f"B. With SQL and web questions\n({n['B']} questions)"]
    note = "Averages per question, same LLM and judge, small samples."

    def both(metric: str, scale: float = 1) -> dict:
        return {s: [tables[e][s][metric] * scale for e in "AB"] for s in COLORS}

    fig, ax = plt.subplots(figsize=(7.2, 4))
    grouped_bars(ax, groups, both("correctness"), "{:.2f}", 1.12)
    finish(fig, "Same correctness on documents, a wide gap beyond them", "correctness.png",
           "Judge's grade from 0 to 1. " + note)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, (metric, label, fmt) in zip(axes, [("seconds", "Seconds (without Groq waits)", "{:.1f}"),
                                               ("llm_calls", "LLM calls", "{:.1f}"), ("tokens", "Tokens", "{:,.0f}")]):
        if metric == "tokens":
            i, o = both("input_tokens"), both("output_tokens")
            values = {s: [a + b for a, b in zip(i[s], o[s])] for s in COLORS}
        else:
            values = both(metric)
        grouped_bars(ax, ["Experiment A", "Experiment B"], values, fmt, max(max(v) for v in values.values()) * 1.15)
        ax.set_title(label, loc="left", fontsize=10, color=MUTED)
    finish(fig, "Cost per question: the agent is several times more expensive", "cost.png", note)

    results, scores = load(RESULTS), load(HERE / "scores.json")
    types: dict[str, dict[str, list]] = {}
    for exp, (questions, systems) in EXPERIMENTS.items():
        for q in questions:
            for system, short in zip(systems, ("classic", "agent")):
                if (key := f"{q['id']}|{system}") in scores and key in results:
                    types.setdefault(q["type"], {"classic": [], "agent": []})[short].append(scores[key]["correctness"])
    labels = [f"{t}\n({len(v['agent'])})" for t, v in types.items()]
    values = {s: [sum(v[s]) / len(v[s]) for v in types.values()] for s in COLORS}
    fig, ax = plt.subplots(figsize=(11, 4))
    grouped_bars(ax, [l.replace("documents + ", "documents\n+ ") for l in labels], values, "{:.2f}", 1.12)
    finish(fig, "Correctness by type of question", "by_type.png",
           "Judge's grade from 0 to 1, number of questions in brackets. The judge was too generous with the classic RAG on 'web' and 'documents + web'.")


if __name__ == "__main__":
    main()
