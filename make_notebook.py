"""Build AGV_DRL_vs_Classical_Colab.ipynb: a self-contained Colab notebook that
writes the project's .py files and runs the full pipeline."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["factory_env.py", "planners.py", "train_rl.py", "evaluate.py", "visualize.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


cells = [
    md("# AI-Driven Vehicle Path Planning Using DRL in Smart Manufacturing\n"
       "Simulation-based comparison of **A\\***, **Dijkstra**, **DQN** and **PPO** for AGV navigation "
       "on a 10 × 10 factory grid.\n\n"
       "Run the cells top to bottom (Runtime → Run all). Each training run takes about 10–20 minutes "
       "on a CPU; lower `STEPS` for a quick test."),
    code("!pip -q install gymnasium stable-baselines3\n!mkdir -p results figures models"),
]
for f in FILES:
    src = open(os.path.join(HERE, f), encoding="utf-8").read()
    cells.append(md(f"### `{f}`"))
    cells.append(code(f"%%writefile {f}\n{src}"))

cells += [
    md("## 1. Train the DRL agents\n`fixed` = trained on the base factory layout (main models); "
       "`random` = layout randomisation (ablation)."),
    code("STEPS = 1_500_000\n"
         "for algo in ['dqn', 'ppo']:\n"
         "    for mode in ['fixed', 'random']:\n"
         "        !python train_rl.py --algo {algo} --mode {mode} --steps {STEPS} --threads 1"),
    md("## 2. Evaluate A*, Dijkstra, DQN and PPO on 100 predefined test episodes per test set"),
    code("!python evaluate.py"),
    md("## 3. Figures and demo"),
    code("!python visualize.py\nfrom IPython.display import Image, display\n"
         "for f in ['learning_curve', 'success_rate', 'efficiency', 'modified_breakdown', 'ablation', 'routes']:\n"
         "    display(Image(f'figures/{f}.png'))\n"
         "display(Image('figures/agv_demo.gif'))"),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for old in ("AGV_DQN_vs_Astar_Colab.ipynb",):
    p = os.path.join(HERE, old)
    if os.path.exists(p):
        os.remove(p)
json.dump(nb, open(os.path.join(HERE, "AGV_DRL_vs_Classical_Colab.ipynb"), "w", encoding="utf-8"), indent=1)
print("Notebook written")
