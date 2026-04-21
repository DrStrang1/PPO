import argparse
import csv
import json
import os
import subprocess
import numpy as np
import matplotlib.pyplot as plt


def run_cmd(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=str, default="python")
    parser.add_argument("--script", type=str, default="main_3_6.py")
    parser.add_argument("--runs_dir", type=str, default="./runs_compact")
    parser.add_argument("--seeds", type=str, default="42,43")
    parser.add_argument("--data_dir", type=str, default="./processed_data")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument(
        "--manual_date_split",
        action="store_true",
        help="啟用時須一併傳入六個 *_date 參數，並轉傳給 main_3_6（不自動依 npz 比例切分）",
    )
    parser.add_argument("--train_start_date", type=str, default="2021-01-04")
    parser.add_argument("--train_end_date", type=str, default="2021-12-31")
    parser.add_argument("--val_start_date", type=str, default="2022-01-04")
    parser.add_argument("--val_end_date", type=str, default="2022-12-30")
    parser.add_argument("--test_start_date", type=str, default="2023-01-03")
    parser.add_argument("--test_end_date", type=str, default="2023-12-29")
    parser.add_argument("--w_max", type=float, default=0.002)
    parser.add_argument("--industry_exposure_radius", type=float, default=0.02)
    parser.add_argument("--factor_exposure_radius", type=float, default=0.8)
    args = parser.parse_args()

    os.makedirs(args.runs_dir, exist_ok=True)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    if args.manual_date_split:
        split_args = [
            "--manual_date_split",
            "--train_start_date",
            args.train_start_date,
            "--train_end_date",
            args.train_end_date,
            "--val_start_date",
            args.val_start_date,
            "--val_end_date",
            args.val_end_date,
            "--test_start_date",
            args.test_start_date,
            "--test_end_date",
            args.test_end_date,
        ]
    else:
        split_args = [
            "--train_ratio",
            str(args.train_ratio),
            "--val_ratio",
            str(args.val_ratio),
        ]

    qp_args = [
        "--w_max",
        str(args.w_max),
        "--industry_exposure_radius",
        str(args.industry_exposure_radius),
        "--factor_exposure_radius",
        str(args.factor_exposure_radius),
    ]

    groups = [
        {"name": "ppo"},
        {"name": "ppo_qp"},
    ]
    all_rows = []

    for group in groups:
        for seed in seeds:
            actor_path = os.path.join(args.runs_dir, f"{group['name']}_seed{seed}.pth")
            metrics_val_path = os.path.join(args.runs_dir, f"{group['name']}_seed{seed}_val.json")
            metrics_test_path = os.path.join(args.runs_dir, f"{group['name']}_seed{seed}_test.json")
            use_llm = False

            train_cmd = [
                args.python,
                args.script,
                "--mode",
                "train",
                "--seed",
                str(seed),
                "--data_dir",
                args.data_dir,
                *split_args,
                "--n_iterations",
                "60",
                "--num_envs",
                "4",
                *qp_args,
            ]
            if use_llm:
                train_cmd.append("--use_llm_signal")
            run_cmd(train_cmd)

            run_cmd(["cp", "./ppo_actor.pth", actor_path])

            def eval_split(mode: str, out_json: str):
                cmd = [
                    args.python,
                    args.script,
                    "--mode",
                    mode,
                    "--seed",
                    str(seed),
                    "--data_dir",
                    args.data_dir,
                    "--actor_model",
                    actor_path,
                    *split_args,
                    "--result_path",
                    out_json,
                    *qp_args,
                ]
                if use_llm:
                    cmd.append("--use_llm_signal")
                if group["name"] == "ppo":
                    cmd.append("--disable_qp_inference")
                run_cmd(cmd)

            eval_split("val", metrics_val_path)
            eval_split("test", metrics_test_path)

            for path, split_name in (
                (metrics_val_path, "val"),
                (metrics_test_path, "test"),
            ):
                with open(path, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                metrics["group"] = group["name"]
                metrics["seed"] = seed
                metrics["split"] = split_name
                all_rows.append(metrics)

    csv_path = os.path.join(args.runs_dir, "compact_metrics.csv")
    keys = [
        "group",
        "seed",
        "split",
        "annualized_excess_return",
        "annualized_excess_vol",
        "excess_sharpe",
        "max_drawdown",
        "avg_daily_turnover",
        "constraint_saturation_rate",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in keys})
    print(f"Saved metrics table: {csv_path}")

    group_names = sorted(set(r["group"] for r in all_rows))
    test_rows = [r for r in all_rows if r.get("split") == "test"]
    means = [
        np.mean([r["excess_sharpe"] for r in test_rows if r["group"] == g])
        for g in group_names
    ]
    plt.figure(figsize=(7, 4))
    plt.bar(group_names, means)
    plt.title("Compact Experiment: Mean Excess Sharpe (test split)")
    plt.ylabel("Excess Sharpe")
    plt.tight_layout()
    fig_path = os.path.join(args.runs_dir, "mean_excess_sharpe.png")
    plt.savefig(fig_path, dpi=150)
    print(f"Saved plot: {fig_path}")


if __name__ == "__main__":
    main()
