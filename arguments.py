import argparse

from dataset_splits import apply_ratio_split_to_args


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "PPO + 可微 QP 層之約束組合框架。"
            "實證預設：FNSPID 公開價量資料之標普 500 子集、2021–2023（由 prepare_dataset_fnspid 建 npz）；"
            "N 與特徵維度一律從 dataset.npz 讀入，無需硬編碼。"
            "可選 --use_llm_signal。"
        )
    )
    parser.add_argument("--mode", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--actor_model", type=str, default="")
    parser.add_argument("--data_dir", type=str, default="./processed_data")
    parser.add_argument(
        "--manual_date_split",
        action="store_true",
        help="使用下方六個日期參數；否則依 dataset.npz 的 dates 連續比例切分（預設 70%%/15%%/15%%）",
    )
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    # 僅在 --manual_date_split 時作為實際區間；否則會被比例切分覆寫
    parser.add_argument("--train_start_date", type=str, default="2021-01-04")
    parser.add_argument("--train_end_date", type=str, default="2021-12-31")
    parser.add_argument("--val_start_date", type=str, default="2022-01-04")
    parser.add_argument("--val_end_date", type=str, default="2022-12-30")
    parser.add_argument("--test_start_date", type=str, default="2023-01-03")
    parser.add_argument("--test_end_date", type=str, default="2023-12-29")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--timesteps_per_batch", type=int, default=4096)
    parser.add_argument("--n_iterations", type=int, default=120)
    parser.add_argument("--n_updates_per_iteration", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--save_freq", type=int, default=10)
    parser.add_argument("--use_llm_signal", action="store_true")
    parser.add_argument("--llm_embedding_dim", type=int, default=8)
    parser.add_argument("--llm_update_interval", type=int, default=5)
    parser.add_argument("--result_path", type=str, default="")
    parser.add_argument("--disable_qp_inference", action="store_true")
    # QP 線性約束半徑（與論文「個股上限／行業暴露／因子暴露」一致，便於靈敏度實驗）
    parser.add_argument(
        "--w_max",
        type=float,
        default=0.002,
        help="單檔權重上界（預設 0.2%%）",
    )
    parser.add_argument(
        "--industry_exposure_radius",
        type=float,
        default=0.02,
        help="|I'w - B| 之行業偏離半徑（相對當日基準暴露 B）",
    )
    parser.add_argument(
        "--factor_exposure_radius",
        type=float,
        default=0.8,
        help="|F'w - P| 之因子偏離半徑（相對當日基準因子暴露 P）",
    )
    args = parser.parse_args()
    if not args.manual_date_split:
        apply_ratio_split_to_args(args)
    return args
