import argparse
from tinygfm.config import load_config
from tinygfm.experiments.runner import run_sweep

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/default.yaml")
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--label-fractions", type=float, nargs="+", default=[1.0])
p.add_argument("--students", nargs="+", default=["micro_cnn"])
p.add_argument("--modes", nargs="+", default=["distill"])
p.add_argument("--task-mode", default="single")
p.add_argument("--output-dir", default=None)
a = p.parse_args()

res = run_sweep(load_config(a.config), a.seeds, a.label_fractions,
                student_sizes=a.students, baseline_modes=a.modes,
                task_mode=a.task_mode, output_dir=a.output_dir)
print(f"Done: {len(res)} runs")
