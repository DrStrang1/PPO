import os
import sys
import warnings
import json
import numpy as np
import torch
import multiprocessing
import random
from gymnasium.vector import AsyncVectorEnv

# ==============================================================================
# 1. SYSTEM CONFIGURATION & OPTIMIZATIONS
# ==============================================================================
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore")

import threadpoolctl
def patch_threadpoolctl():
    candidates = list(dir(threadpoolctl))
    if hasattr(threadpoolctl, '_ThreadpoolInfo'): candidates.append('_ThreadpoolInfo')
    for name in candidates:
        if not hasattr(threadpoolctl, name): continue
        obj = getattr(threadpoolctl, name)
        if isinstance(obj, type) and hasattr(obj, 'get_version'):
            original_get_version = obj.get_version
            def safe_get_version(self):
                try:
                    val = original_get_version(self)
                    return val if val else "0.0.0"
                except: return "0.0.0"
            obj.get_version = safe_get_version
patch_threadpoolctl()

# Local Imports
from arguments import get_args
from my_ppo_3_6 import PPO
from network_3_6 import ConstrainedActor
from portfolio_env import PortfolioEnv, TRANSACTION_COST_RATE
from data_processor import DataLoader
from constraints_3_6 import QPMatrixBuilder # 导入新的构建器
from llm.factory import create_llm_client

# ==============================================================================
# HELPER: Environment Factory
# ==============================================================================
def make_env_fn(data_loader_ref, N_stocks, N_features, start_idx, end_idx):
    def _init():
        return PortfolioEnv(
            data_processor=data_loader_ref,
            N_stocks=N_stocks,
            F_features=N_features,  # 每檔觀測維度 = raw features + 基準權重，由 npz 與 DataLoader 決定
            start_idx=start_idx,
            end_idx=end_idx,
        )

    return _init


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ==============================================================================
# TRAIN FUNCTION
# ==============================================================================
def train(data_loader, matrix_builder, args, N_STOCKS, N_FEATURES_TOTAL ,device ):
    print(f"\n" + "="*50)
    print(f"TRAINING MODE (QPTH Solver)")
    print(f"="*50)

    TRAIN_START_DATE = args.train_start_date
    TRAIN_END_DATE   = args.train_end_date
    
    t_start = data_loader.get_index_for_date(TRAIN_START_DATE)
    t_end   = data_loader.get_index_for_date(TRAIN_END_DATE)
    
    print(f"Training Period: {TRAIN_START_DATE} -> {TRAIN_END_DATE} (Total: {t_end - t_start} days)")

    hyperparameters = {
        'timesteps_per_batch': args.timesteps_per_batch,
        'max_timesteps_per_episode': (t_end - t_start), 
        'gamma': 0.99, 
        'n_updates_per_iteration': args.n_updates_per_iteration,
        'lr': args.lr,
        'clip': args.clip,
        'n_iterations': args.n_iterations,
        'save_freq': args.save_freq
    }

    llm_client = create_llm_client() if args.use_llm_signal else None
    hyperparameters.update({
        "use_llm_signal": args.use_llm_signal,
        "llm_client": llm_client,
        "llm_embedding_dim": args.llm_embedding_dim,
        "llm_update_interval": args.llm_update_interval,
    })

    NUM_ENVS = args.num_envs
    print(f"Spawning {NUM_ENVS} Parallel Environments...")
    
    env_fns = [make_env_fn(data_loader, N_STOCKS, N_FEATURES_TOTAL, t_start, t_end) 
               for _ in range(NUM_ENVS)]
    
    vec_env = AsyncVectorEnv(env_fns, shared_memory=False, context='spawn')

    # 初始化 PPO，传入 matrix_builder
    model = PPO(
        policy_class=ConstrainedActor, 
        env=vec_env, 
        feature_dim_per_stock=N_FEATURES_TOTAL, 
        matrix_builder=matrix_builder, 
        device = device,
        **hyperparameters
    )
    
    if args.actor_model != '':
        print(f"Resuming training from {args.actor_model}...")
        model.actor.load_state_dict(torch.load(args.actor_model))

    try:
        total_steps = hyperparameters['timesteps_per_batch'] * hyperparameters['n_iterations']
        model.learn(total_timesteps=total_steps)
    finally:
        vec_env.close()

# ==============================================================================
# BACKTEST (test / val 共用)
# ==============================================================================
def run_backtest(
    data_loader,
    matrix_builder,
    args,
    N_STOCKS,
    N_FEATURES_TOTAL,
    device,
    start_date: str,
    end_date: str,
    result_path: str,
    split_label: str,
):
    print(f"\n" + "="*50)
    print(f"{split_label.upper()} MODE (Backtest)")
    print(f"="*50)

    if args.actor_model == "":
        print("ERROR: --actor_model is required for val/test.")
        sys.exit(1)

    t_start = data_loader.get_index_for_date(start_date)
    t_end = data_loader.get_index_for_date(end_date)

    print(f"Period: {start_date} -> {end_date}")

    env = PortfolioEnv(
        data_processor=data_loader, 
        N_stocks=N_STOCKS, 
        F_features=N_FEATURES_TOTAL,
        start_idx=t_start,
        end_idx=t_end
    )
    
    model = PPO(
        policy_class=ConstrainedActor, 
        env=env, 
        feature_dim_per_stock=N_FEATURES_TOTAL, 
        matrix_builder=matrix_builder, 
        timesteps_per_batch=1,
        use_llm_signal=args.use_llm_signal,
        llm_client=create_llm_client() if args.use_llm_signal else None,
        llm_embedding_dim=args.llm_embedding_dim,
        llm_update_interval=args.llm_update_interval,
        device=device 
    )
    
    print(f"Loading weights from {args.actor_model}...")
    model.actor.load_state_dict(torch.load(args.actor_model))
    model.actor.eval()

    obs, info = env.reset()
    done = False
    
    # --- 统计容器 ---
    portfolio_values = [1.0]
    daily_port_returns = []
    daily_bench_returns = []
    daily_max_weights = []  # 新增：记录每日最大持仓
    daily_turnovers = []
    
    from tqdm import tqdm
    pbar = tqdm(total=(t_end - t_start), desc=f"Backtest[{split_label}]")

    while not done:
        # 1. 获取动作（带 qpth 约束）
        date_idx = info.get('date_index', env.date_index)
        action, _, _, _ = model.get_action(
            obs, date_idx, use_qp=(not args.disable_qp_inference)
        )
        
        # --- 核心：捕捉当前步的最大权重 ---
        current_max_w = action.max()
        daily_max_weights.append(current_max_w)
        
        pbar.set_postfix(
            {"MaxW": f"{current_max_w:.5f}", "Sum": f"{action.sum():.2f}", "cap": args.w_max}
        )

        # 2. 执行环境步进
        obs, reward, terminated, truncated, info = env.step(action.squeeze())
        done = terminated or truncated
        
        # 保存每日收益数据
        daily_port_returns.append(info['portfolio_return'])
        daily_bench_returns.append(info['benchmark_return'])
        daily_turnovers.append(info["cost"] / TRANSACTION_COST_RATE)
        portfolio_values.append(portfolio_values[-1] * (1 + info['portfolio_return']))
        
        pbar.update(1)
    
    pbar.close()

    # =============================================================
    # 3. 计算指标 (Metrics Calculation)
    # =============================================================
    port_rets = np.array(daily_port_returns)
    bench_rets = np.array(daily_bench_returns)
    max_weights_arr = np.array(daily_max_weights)
    
    # A. 超额收益与夏普
    excess_rets = port_rets - bench_rets
    ann_excess_ret = np.mean(excess_rets) * 252
    ann_excess_vol = np.std(excess_rets) * np.sqrt(252)
    excess_sharpe = ann_excess_ret / ann_excess_vol if ann_excess_vol > 1e-9 else 0.0

    # B. 累计收益与回撤
    total_cum_ret = portfolio_values[-1] - 1.0
    total_bench_ret = np.prod(1 + bench_rets) - 1
    curve = np.array(portfolio_values)
    running_max = np.maximum.accumulate(curve)
    drawdowns = (curve - running_max) / np.maximum(running_max, 1e-8)
    max_drawdown = drawdowns.min()

    # C. 約束飽和度（觸及單檔上界 w_max 的交易日比例）
    sat_thr = max(args.w_max * 0.999, args.w_max - 1e-6)
    saturation_rate = float(np.mean(max_weights_arr >= sat_thr) * 100.0)
    avg_max_weight = np.mean(max_weights_arr)
    turnover = np.mean(np.array(daily_turnovers)) if len(daily_turnovers) > 0 else 0.0

    # 4. 打印完整报告
    print(f"\n" + "*"*50)
    print(f"{'BACKTEST STATISTICAL REPORT':^50}")
    print(f"*"*50)
    print(f"Total Trading Days:         {len(daily_port_returns)}")
    print(f"Final Cumulative Return:    {total_cum_ret*100:8.2f}%")
    print(f"Benchmark Return:           {total_bench_ret*100:8.2f}%")
    print(f"--------------------------------------------------")
    print(f"Annualized Excess Return:   {ann_excess_ret*100:8.2f}%")
    print(f"Annualized Excess Vol:      {ann_excess_vol*100:8.2f}%")
    print(f"EXCESS SHARPE RATIO:        {excess_sharpe:8.4f}")
    print(f"MAX DRAWDOWN:               {max_drawdown*100:8.2f}%")
    print(f"--------------------------------------------------")
    print(f"CONSTRAINT ANALYSIS:")
    print(f"Avg Daily Max Weight:       {avg_max_weight:8.5f}")
    print(f"Constraint Saturation Rate: {saturation_rate:8.2f}% (Days at w_max={args.w_max})")
    print(f"Avg Daily Turnover:         {turnover:8.5f}")
    print(f"*"*50 + "\n")

    metrics = {
        "split": split_label,
        "period_start": start_date,
        "period_end": end_date,
        "trading_days": len(daily_port_returns),
        "cumulative_return": float(total_cum_ret),
        "benchmark_return": float(total_bench_ret),
        "annualized_excess_return": float(ann_excess_ret),
        "annualized_excess_vol": float(ann_excess_vol),
        "excess_sharpe": float(excess_sharpe),
        "max_drawdown": float(max_drawdown),
        "constraint_saturation_rate": float(saturation_rate),
        "avg_max_weight": float(avg_max_weight),
        "avg_daily_turnover": float(turnover),
    }
    out_path = result_path or args.result_path
    if out_path:
        result_dir = os.path.dirname(out_path)
        if result_dir:
            os.makedirs(result_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Saved metrics to {out_path}")
    return metrics


def test(data_loader, matrix_builder, args, N_STOCKS, N_FEATURES_TOTAL, device):
    return run_backtest(
        data_loader,
        matrix_builder,
        args,
        N_STOCKS,
        N_FEATURES_TOTAL,
        device,
        args.test_start_date,
        args.test_end_date,
        args.result_path,
        "test",
    )


def validate(data_loader, matrix_builder, args, N_STOCKS, N_FEATURES_TOTAL, device):
    return run_backtest(
        data_loader,
        matrix_builder,
        args,
        N_STOCKS,
        N_FEATURES_TOTAL,
        device,
        args.val_start_date,
        args.val_end_date,
        args.result_path,
        "val",
    )

# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == '__main__':
    # 必须设置 spawn 模式
    multiprocessing.set_start_method('spawn', force=True)
    
    args = get_args()
    set_seed(args.seed)

    # 1. 自动检测设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")

    # 2. 加载数据
    data_dir = args.data_dir
    try:
        data_loader = DataLoader(data_dir=data_dir)
    except FileNotFoundError:
        print(f"Error: Processed data not found.")
        sys.exit(1)

    # 3. 提取配置
    N_STOCKS = data_loader.N_stocks 
    N_FEATURES_TOTAL = data_loader.N_features 
    N_FACTORS = data_loader.daily_factor_matrix.shape[2] 
    
    # 4. 构建 QP 矩阵构建器 (传入 device)
    industry_matrix_I_np = data_loader.get_static_industry_matrix()
    matrix_builder = QPMatrixBuilder(
        N_stocks=N_STOCKS,
        industry_matrix_I_np=industry_matrix_I_np,
        N_factors=N_FACTORS,
        device=device,
        w_max=args.w_max,
        industry_exposure_radius=args.industry_exposure_radius,
        factor_exposure_radius=args.factor_exposure_radius,
    )

    print(
        f"Universe: N={N_STOCKS}, obs/F per stock={N_FEATURES_TOTAL}, "
        f"K={N_FACTORS}, QP w_max={args.w_max}"
    )

    # 5. 运行
    if args.mode == "train":
        train(data_loader, matrix_builder, args, N_STOCKS, N_FEATURES_TOTAL, device)
    elif args.mode == "val":
        validate(data_loader, matrix_builder, args, N_STOCKS, N_FEATURES_TOTAL, device)
    else:
        test(data_loader, matrix_builder, args, N_STOCKS, N_FEATURES_TOTAL, device)