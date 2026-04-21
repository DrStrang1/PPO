"""
PPO 主體：訓練時 rollout 對環境動作採 Gaussian 採樣後經 softmax 可行化（與常見實作一致）；
驗證／測試時可由 `get_action(..., use_qp=True)` 經 qpth 硬約束投影（見 network_3_6.ConstrainedActor）。
標的數 N 由環境與資料載入器決定，網路結構隨 obs_dim、act_dim 自動對齊。
"""

import gymnasium as gym
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam 
from torch.distributions import Normal
from tqdm import tqdm
import sys

class ValueNetwork(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        hidden = 512
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        return self.net(obs)

class PPO: # 模块化设计 : 定义了智能体如何“学习”，即 PPO 的数学公式 ,具体算法
    def __init__(self, policy_class, env, feature_dim_per_stock, matrix_builder, device, **hyperparameters):
        self.device = device
        self.env = env
        
        # 判定环境维度
        if hasattr(env, "single_action_space"):
            self.act_dim = env.single_action_space.shape[0]
            self.is_vector_env = True
            self.num_envs = env.num_envs
        else:
            self.act_dim = env.action_space.shape[0]
            self.is_vector_env = False
            self.num_envs = 1

        self.N_stocks = self.act_dim
        self.feature_dim_per_stock = feature_dim_per_stock
        self.obs_dim = self.N_stocks * self.feature_dim_per_stock
        
        try:
            if self.is_vector_env:
                self.data_loader = env.get_attr('dp')[0]
            else:
                self.data_loader = env.dp
        except Exception as e:
            print(f"CRITICAL WARNING: Could not extract data_loader: {e}")

        # 1. 初始化超参数
        self._init_hyperparameters(hyperparameters)

        # 2. 保存 QP 矩阵构建器
        self.matrix_builder = matrix_builder

        self.use_llm_signal = hyperparameters.get("use_llm_signal", False)
        self.llm_client = hyperparameters.get("llm_client", None)
        self.llm_embedding_dim = int(hyperparameters.get("llm_embedding_dim", 8))
        self.llm_update_interval = max(1, int(hyperparameters.get("llm_update_interval", 5)))
        self.llm_cache = {}
        self.step_counter = 0

        # 3. 初始化网络
        self.actor = policy_class(
            self.obs_dim,
            self.act_dim,
            matrix_builder=self.matrix_builder,
            n_stocks=self.N_stocks,
            llm_embed_dim=self.llm_embedding_dim if self.use_llm_signal else 0,
        ).to(self.device)
        self.critic = ValueNetwork(self.obs_dim).to(self.device)

        # 4. 可学习的探索标准差
        self.log_std = nn.Parameter(torch.full((self.act_dim,), np.log(0.5)).to(self.device))

        # 5. 优化器
        self.actor_optim = Adam([
            {'params': self.actor.parameters()},
            {'params': [self.log_std], 'lr': self.lr}
        ], lr=self.lr)
        self.critic_optim = Adam(self.critic.parameters(), lr=self.lr)

        # 6. 状态记录
        self.logger = {
            'delta_t': time.time_ns(), 't_so_far': 0, 'i_so_far': 0,
            'batch_lens': [], 'batch_rews': [], 'actor_losses': [],
        }
        self.env_rewards_tracker = [[] for _ in range(self.num_envs)]
        self.env_lens_tracker = [0 for _ in range(self.num_envs)]
        self.last_obs, self.last_info = self.env.reset()

    def sanitize_input(self, tensor):
        """增强版输入清洗，彻底杜绝 NaN 进入网络"""
        if torch.isnan(tensor).any() or torch.isinf(tensor).any():
            tensor = torch.nan_to_num(tensor, nan=0.0, posinf=1.0, neginf=-1.0)
        return torch.clamp(tensor, min=-10.0, max=10.0)

    def _state_to_prompt(self, obs_vec, date_idx):
        obs_2d = obs_vec.reshape(self.N_stocks, self.feature_dim_per_stock)
        feature_means = np.mean(obs_2d, axis=0)
        feature_stds = np.std(obs_2d, axis=0)
        summary = {
            "date_index": int(date_idx),
            "feature_means": np.round(feature_means, 6).tolist(),
            "feature_stds": np.round(feature_stds, 6).tolist(),
        }
        return (
            "You are a market regime detector. Return exactly "
            f"{self.llm_embedding_dim} floats in JSON array under key 'embedding'. "
            f"Input summary: {summary}"
        )

    def _llm_embedding_for_batch(self, obs_batch, env_date_indices):
        batch_size = obs_batch.shape[0]
        if not self.use_llm_signal or self.llm_client is None:
            return torch.zeros((batch_size, self.llm_embedding_dim), device=self.device)

        if isinstance(env_date_indices, (int, np.integer)):
            indices = [int(env_date_indices)] * batch_size
        else:
            indices = [int(i) for i in env_date_indices]
        if len(indices) != batch_size:
            indices = [indices[0]] * batch_size

        embeddings = []
        for i in range(batch_size):
            idx = indices[i]
            cache_key = (idx, self.step_counter // self.llm_update_interval)
            if cache_key in self.llm_cache:
                emb = self.llm_cache[cache_key]
            else:
                prompt = self._state_to_prompt(obs_batch[i].detach().cpu().numpy(), idx)
                emb = self.llm_client.get_embedding(
                    prompt=prompt, dim=self.llm_embedding_dim
                )
                self.llm_cache[cache_key] = emb
            embeddings.append(emb)

        emb_tensor = torch.tensor(np.array(embeddings), dtype=torch.float, device=self.device)
        return emb_tensor

    def get_action(self, obs, env_date_indices, use_qp=False):
        if isinstance(obs, np.ndarray):
            obs_tensor = torch.tensor(obs, dtype=torch.float, device=self.device)
        else:
            obs_tensor = obs.to(self.device)
        
        # 修复回测时的维度问题
        if obs_tensor.ndimension() == 1:
            obs_tensor = obs_tensor.unsqueeze(0)
        
        obs_tensor = self.sanitize_input(obs_tensor)
        llm_embedding = self._llm_embedding_for_batch(obs_tensor, env_date_indices)
        mean_ideal = self.actor(obs_tensor, llm_embedding=llm_embedding)
        std = torch.exp(torch.clamp(self.log_std, min=-2.0, max=0.5))
        dist = Normal(mean_ideal, std)
        
        action_sample = dist.sample()
        log_prob = dist.log_prob(action_sample).sum(dim=-1)
        
        if not use_qp:
            action_constrained = torch.softmax(action_sample, dim=-1)
        else:
            # 准备回测数据
            B_list, P_list, F_list = [], [], []
            indices = [env_date_indices] if isinstance(env_date_indices, (int, np.integer)) else env_date_indices
            for d in indices:
                B_list.append(self.data_loader.get_benchmark_industry_exposure(d))
                P_list.append(self.data_loader.get_benchmark_factor_exposure(d))
                F_list.append(self.data_loader.get_daily_factor_matrix(d))
            
            # 确保 B_J 和 P_k 形状正确 (Batch, Dim)
            B_J_t = torch.tensor(np.stack(B_list), dtype=torch.float, device=self.device).squeeze(-1)
            P_k_t = torch.tensor(np.stack(P_list), dtype=torch.float, device=self.device).squeeze(-1)
            F_t = torch.tensor(np.stack(F_list), dtype=torch.float, device=self.device)
            
            action_constrained = self.actor.get_constrained_action(action_sample, B_J_t, P_k_t, F_t)
        
        self.step_counter += 1
        return action_constrained.detach().cpu().numpy(), \
               log_prob.detach(), \
               action_sample.detach(), \
               llm_embedding.detach()


    def rollout(self, current_iteration):
        batch_obs, batch_raw_acts, batch_log_probs, batch_llm_embeddings, step_rews, step_dones, batch_lens = [], [], [], [], [], [], []
        obs = self.last_obs
        info = self.last_info
        
        t = 0
        pbar = tqdm(total=self.timesteps_per_batch, desc=f"Collecting Batch {current_iteration+1}", leave=False)

        while t < self.timesteps_per_batch:
            t += self.num_envs 
            pbar.update(self.num_envs)

            curr_date_idx = info.get('date_index', [0]*self.num_envs) if self.is_vector_env else info.get('date_index', 0)
            batch_obs.append(obs)

            # 获取动作：注意我们需要原始采样值来进行训练
            action_env, log_prob, raw_act, llm_emb = self.get_action(obs, curr_date_idx, use_qp=False)
            
            next_obs, rews, terminateds, truncateds, next_info = self.env.step(action_env)

            batch_raw_acts.append(raw_act) # 存储原始采样
            batch_log_probs.append(log_prob)
            batch_llm_embeddings.append(llm_emb)
            step_rews.append(rews)
            
            dones = np.logical_or(terminateds, truncateds) if self.is_vector_env else [terminateds or truncateds]
            rews_arr = rews if self.is_vector_env else [rews]
            step_dones.append(dones)
            
            for i in range(self.num_envs):
                self.env_rewards_tracker[i].append(rews_arr[i])
                self.env_lens_tracker[i] += 1
                if dones[i]:
                    batch_lens.append(self.env_lens_tracker[i])
                    self.logger['batch_rews'].append(np.sum(self.env_rewards_tracker[i]))
                    self.env_rewards_tracker[i], self.env_lens_tracker[i] = [], 0
            obs, info = next_obs, next_info

        pbar.close()
        self.last_obs, self.last_info = obs, info

        # 整理 Tensor 并确保在设备上
        b_obs = torch.tensor(np.array(batch_obs), dtype=torch.float, device=self.device).reshape(-1, self.obs_dim)
        b_acts = torch.stack(batch_raw_acts).reshape(-1, self.act_dim).to(self.device)
        b_log_probs = torch.stack(batch_log_probs).flatten().to(self.device)
        if self.use_llm_signal:
            b_llm = torch.stack(batch_llm_embeddings).reshape(-1, self.llm_embedding_dim).to(self.device)
        else:
            b_llm = torch.zeros((b_obs.shape[0], self.llm_embedding_dim), device=self.device)
        
        with torch.no_grad():
            last_v = self.critic(self.sanitize_input(torch.tensor(obs, dtype=torch.float, device=self.device))).squeeze().cpu().numpy()
            
        b_rtgs = self.compute_rtgs(step_rews, step_dones, last_v).to(self.device)
        return b_obs, b_acts, b_log_probs, b_rtgs, b_llm, batch_lens

    def compute_rtgs(self, step_rews, step_dones, last_v):
        returns = [None] * len(step_rews)
        R = torch.tensor(last_v, dtype=torch.float)
        for t in reversed(range(len(step_rews))):
            R = torch.tensor(step_rews[t], dtype=torch.float) + self.gamma * R * (1 - torch.tensor(step_dones[t], dtype=torch.float))
            returns[t] = R
        return torch.stack(returns).flatten()

    def learn(self, total_timesteps):
        t_so_far, i_so_far = 0, 0
        pbar_total = tqdm(total=total_timesteps, desc="Total Progress")

        while t_so_far < total_timesteps: 
            b_obs, b_acts, b_log_probs, b_rtgs, b_llm, b_lens = self.rollout(i_so_far) 
            t_so_far += b_obs.shape[0]
            i_so_far += 1
            pbar_total.update(b_obs.shape[0])

            # 计算优势：必须使用 no_grad
            with torch.no_grad():
                V, _ = self.evaluate(b_obs, b_acts, b_llm)
                A_k = b_rtgs - V
                A_k = (A_k - A_k.mean()) / (A_k.std() + 1e-10)

            # Mini-batch 优化
            mini_batch_size = 1024 
            indices = np.arange(b_obs.shape[0])
            
            for _ in range(self.n_updates_per_iteration):
                np.random.shuffle(indices)
                for start in range(0, b_obs.shape[0], mini_batch_size):
                    end = start + mini_batch_size
                    idx = indices[start:end]
                    
                    mb_obs, mb_acts = b_obs[idx], b_acts[idx]
                    mb_rtgs, mb_log_probs, mb_adv = b_rtgs[idx], b_log_probs[idx], A_k[idx]
                    mb_llm = b_llm[idx]

                    curr_V, curr_log_probs = self.evaluate(mb_obs, mb_acts, mb_llm)
                    
                    # 【加固】：Ratio 计算
                    log_ratio = curr_log_probs - mb_log_probs
                    ratios = torch.exp(torch.clamp(log_ratio, min=-10.0, max=2.0))
                    
                    surr1 = ratios * mb_adv
                    surr2 = torch.clamp(ratios, 1 - self.clip, 1 + self.clip) * mb_adv
                    
                    actor_loss = (-torch.min(surr1, surr2)).mean()
                    critic_loss = nn.MSELoss()(curr_V, mb_rtgs)

                    if torch.isnan(actor_loss):
                        print("Warning: Actor Loss is NaN, skipping this batch.")
                        continue

                    # 更新 Actor
                    self.actor_optim.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                    self.actor_optim.step()

                    # 更新 Critic
                    self.critic_optim.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                    self.critic_optim.step()
                    
                    self.logger['actor_losses'].append(actor_loss.detach().item())

            self.logger['i_so_far'] = i_so_far
            self._log_summary()
            if i_so_far % self.save_freq == 0:
                torch.save(self.actor.state_dict(), './ppo_actor.pth')
        pbar_total.close()

    def evaluate(self, obs, acts, llm_embedding=None):
        """
        评估动作的价值和概率密度。
        这里的 acts 应该是 rollout 阶段存储的 Raw Action。
        """
        obs = self.sanitize_input(obs)
        V = self.critic(obs).squeeze() 
        mean = self.actor(obs, llm_embedding=llm_embedding)
        std = torch.exp(torch.clamp(self.log_std, min=-2.0, max=0.5))
        dist = Normal(mean, std)
        # 对 Raw Action 计算 log_prob
        log_probs = dist.log_prob(acts).sum(dim=-1)
        return V, log_probs

    def _init_hyperparameters(self, hyperparameters):
        self.timesteps_per_batch = 8192
        self.gamma = 0.99
        self.n_updates_per_iteration = 5
        self.lr = 1e-4  # 推荐使用较小的学习率
        self.clip = 0.2
        self.save_freq = 5
        for param, val in hyperparameters.items():
            setattr(self, param, val)

    def _log_summary(self):
        avg_ep_rews = np.mean(self.logger['batch_rews']) if self.logger['batch_rews'] else 0
        avg_loss = np.mean(self.logger['actor_losses']) if self.logger['actor_losses'] else 0
        tqdm.write(f"Itr {self.logger['i_so_far']} | Avg Ret: {avg_ep_rews:.4f} | Loss: {avg_loss:.4f}")
        self.logger['batch_rews'], self.logger['actor_losses'] = [], []