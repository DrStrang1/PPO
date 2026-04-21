import gymnasium as gym
from gymnasium import spaces
import numpy as np

# 與換手率還原一致：cost = turnover * TRANSACTION_COST_RATE（單邊約 5bps）
TRANSACTION_COST_RATE = 0.0005


class PortfolioEnv(gym.Env):  # 与gym接口；计算reward；观察--决策--反馈
    def __init__(self, data_processor, N_stocks, F_features, start_idx=0, end_idx=None):
        super().__init__()

        # Data and Dimensions
        self.dp = data_processor 
        self.N_stocks = N_stocks
        self.F_features = F_features 
        
        # Time Management
        self.start_idx = start_idx
        # If end_idx is not provided, run until the end of data
        if end_idx is None:
            self.end_idx = self.dp.total_days - 1
        else:
            self.end_idx = min(end_idx, self.dp.total_days - 1)
        
        self.date_index = self.start_idx

        # Observation Space: N_stocks * F_features（N、F 由 dataset.npz 與 DataLoader 決定）
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(N_stocks * F_features,), dtype=np.float32
        )

        # Action Space: N_stocks (Weights)
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(N_stocks,), dtype=np.float32
        )
        
        # Initialize weights (Use today's benchmark weights, not static)
        self.current_weights = self.dp.get_daily_benchmark_weights(self.start_idx)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # --- FIX: Set index to start_idx (Do not reset to 0) ---
        self.date_index = self.start_idx
        
        # Reset weights to the benchmark weights of the starting day
        self.current_weights = self.dp.get_daily_benchmark_weights(self.date_index)
        
        observation = self._get_observation()
        
        # Pass date_index in info so PPO knows which constraints to load
        info = {'date_index': self.date_index}
        return observation, info

    def _get_observation(self): # 提取数据 
        """
        觀測：每檔股票為 [feature_1, …, feature_F] 與當日基準權重拼接；F 由 dataset.npz 之 features 最後維度決定（本畢設 FNSPID 路徑下 F=3 因子 + 1 維基準 = 4）。
        """
        # 1. Raw features（維度 = npz 之 features 最後一維，本專案 FNSPID 路徑下常為 3）
        raw_features = self.dp.get_features(self.date_index) 
        
        # 2. Get Dynamic Benchmark Weights (N_stocks,)
        # --- FIX: Use daily weights, not static ---
        bench_weights = self.dp.get_daily_benchmark_weights(self.date_index)
        
        # 3. Reshape for concatenation (N, 1)
        if bench_weights.ndim == 1:
            bench_weights_feature = bench_weights.reshape(-1, 1)
        else:
            bench_weights_feature = bench_weights
            
        # 4. Concatenate: (N, 3) + (N, 1) -> (N, 4)
        current_features = np.hstack([raw_features, bench_weights_feature])
        
        # Debug check for NaNs (Optional, can comment out for speed)
        if np.isnan(current_features).any():
            current_features = np.nan_to_num(current_features, nan=0.0)
        
        # 5. Flatten to (N*4,)
        return current_features.flatten() # MLP只能接收一维输入
    
    def step(self, action):
        """
        Executes the action, calculates reward, and advances time.
        """
        # 1. Check Termination BEFORE accessing data to prevent out-of-bounds errors
        if self.date_index >= self.end_idx:
            # Return final observation, 0 reward, terminated=True
            return self._get_observation(), 0.0, True, False, {'date_index': self.date_index}

        # 2. Get Data for Next Day (t+1)
        # Note: action is taken at 'date_index', result depends on 'date_index + 1' returns
        next_returns = self.dp.get_returns(self.date_index + 1).squeeze()
        
        # 3. Get Benchmark Weights
        benchmark_weights_1d = self.dp.get_daily_benchmark_weights(self.date_index).squeeze()
        action_1d = action.squeeze()

        # ==================================================================
        # ROBUST BENCHMARK CALCULATION (Fixes the -96% crash)
        # ==================================================================
        # Problem: If benchmark holds stocks with return 0.0 (suspended/missing data),
        # it drags performance down artificially. We must normalize to ACTIVE stocks.
        
        # Identify stocks that are active (non-zero return or explicitly masked)
        # using a small epsilon for float comparison
        active_mask = np.abs(next_returns) > 1e-8 
        
        active_bench_weights = benchmark_weights_1d * active_mask # 当前真正可交易的基准股票总权重
        sum_active_weights = np.sum(active_bench_weights)

        if sum_active_weights > 1e-6:
            # Re-normalize so weights sum to 1.0 among active stocks
            active_bench_weights /= sum_active_weights
            benchmark_return = np.dot(active_bench_weights, next_returns) # 修正后的基准当日总收益。
        else:
            # Fallback: If no active stocks found (rare), use raw calculation
            benchmark_return = np.dot(benchmark_weights_1d, next_returns) 
        # ==================================================================

        portfolio_return = np.dot(action_1d, next_returns) # action实际就是权重 
        
        excess_return = portfolio_return - benchmark_return 
        cost = self._calculate_transaction_cost(action_1d)
        
        risk_aversion_lambda = 5.0 # 可调节的风险厌恶系数 ， 为什么是5？
        
        volatility_penalty = risk_aversion_lambda * (excess_return ** 2)  #平方惩罚项，近似方差
        
        reward = excess_return - volatility_penalty - cost #核心：奖励函数= 收益 - 风险 - 交易成本
        # ==================================================================

        # 6. Advance Time
        self.date_index += 1
        self.current_weights = action_1d.copy() 
        
        # 7. Prepare Observation for Next Step
        # Check termination again after incrementing
        terminated = self.date_index >= self.end_idx
        truncated = False
        
        # If terminated, we still return the obs (usually the last valid one or next one)
        observation = self._get_observation()
        
        info = {
            'portfolio_return': portfolio_return, 
            'benchmark_return': benchmark_return,
            'excess_return': excess_return,
            'cost': cost,
            'date_index': self.date_index 
        }

        return observation, reward, terminated, truncated, info

    def _calculate_transaction_cost(self, new_weights_1d):
        """
        Calculates transaction cost based on turnover.
        """
        cost_rate = TRANSACTION_COST_RATE
        
        current_weights_1d = self.current_weights.squeeze()
        
        # Turnover = sum(|w_new - w_old|) / 2
        turnover = np.sum(np.abs(new_weights_1d - current_weights_1d)) / 2
        return turnover * cost_rate