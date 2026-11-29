import subprocess
import sys

MUS = [0.5, 0.6,0.7,0.8,0.9,1.0]

CONFIGS = {
    "ppo_base": ["--drivers", "ppo", "--bestmodel", "runs/ppo/full_v0fix"],
     "ppo_dr": ["--drivers", "ppo", "--bestmodel", "runs/ppo/dr_s1"],
    "pure_pursuit": ["--drivers", "pure_pursuit"],
    "mpcc": ["--drivers", "mpcc"],
}


def run(label, flags, mu):
    out_path = f"results/mu_sweep/{label}"
    cmd = [
        sys.executable,
        "-m",
        "eval.evaluate",
        *flags,
        "--mu-scale",
        str(mu),
        "--controllers-assume-mu",
        "1.0",
        "--tracks",
        "training",
        "hidden",
        "--laps",
        "2",
        "--out",
        out_path,
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    for label, flags in CONFIGS.items():
        for mu in MUS:
            run(label, flags, mu)


if __name__ == "__main__":
    main()