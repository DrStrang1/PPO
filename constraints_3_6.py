import torch
import numpy as np


class QPMatrixBuilder:
    def __init__(
        self,
        N_stocks,
        industry_matrix_I_np,
        N_factors,
        device="cpu",
        w_max: float = 0.002,
        industry_exposure_radius: float = 0.02,
        factor_exposure_radius: float = 0.8,
    ):
        """
        構建 qpth 所需 Q、p 與逐批 G、h（盒約束、行業、因子暴露）。
        半徑參數與論文實驗「約束靈敏度」章節對齊，可由 `arguments.get_args()` 注入。
        """
        self.N = N_stocks
        self.N_ind = industry_matrix_I_np.shape[1]
        self.N_fac = N_factors
        self.device = device
        self.w_max = float(w_max)
        self.industry_exposure_radius = float(industry_exposure_radius)
        self.factor_exposure_radius = float(factor_exposure_radius)

        # 1. 静态数据转为 Tensor
        self.I_static = torch.tensor(industry_matrix_I_np, dtype=torch.float, device=device)
        
        # 2. 目标函数: min ||w - w_ideal||^2 -> 展开为 1/2 w.T @ Q @ w + p.T @ w
        # Q = 2 * I (单位阵)
        self.Q = (torch.eye(self.N, device=device) * 2.0)
        
        # 3. 等式约束: sum(w) = 1  -> A @ w = b
        self.A = torch.ones((1, self.N), device=device)
        self.b = torch.tensor([1.0], device=device)
        
        # 4. 盒約束 0 <= w <= w_max（實際以 build_gh 內批次張量為準）
        G_bounds = torch.cat(
            [-torch.eye(self.N, device=device), torch.eye(self.N, device=device)], dim=0
        )
        self.G_bounds = G_bounds

    def build_gh(self, B_J_tensor, P_k_tensor, F_tensor):
        batch_size = B_J_tensor.shape[0]
        device = B_J_tensor.device
        
        # --- 统一维度 ---
        if B_J_tensor.dim() == 3: B_J_tensor = B_J_tensor.squeeze(-1)
        if P_k_tensor.dim() == 3: P_k_tensor = P_k_tensor.squeeze(-1)

        # --- 1. 權重盒約束：0 <= w <= w_max ---
        wm = self.w_max
        G_box = torch.cat(
            [-torch.eye(self.N, device=device), torch.eye(self.N, device=device)], dim=0
        )
        h_box = torch.cat(
            [torch.zeros(self.N, device=device), torch.ones(self.N, device=device) * wm],
            dim=0,
        )
        
        G_box_batched = G_box.unsqueeze(0).expand(batch_size, -1, -1)
        h_box_batched = h_box.unsqueeze(0).expand(batch_size, -1)

        # --- 2. 行業暴露 |I'w - B| <= r_ind ---
        r_ind = self.industry_exposure_radius
        G_ind = torch.cat([self.I_static.T, -self.I_static.T], dim=0)
        G_ind_batched = G_ind.unsqueeze(0).expand(batch_size, -1, -1)

        h_ind = torch.cat([B_J_tensor + r_ind, r_ind - B_J_tensor], dim=1)

        # --- 3. 因子暴露 |F'w - P| <= r_fac ---
        r_fac = self.factor_exposure_radius
        F_T = F_tensor.transpose(1, 2)
        G_fac = torch.cat([F_T, -F_T], dim=1)

        h_fac = torch.cat([P_k_tensor + r_fac, r_fac - P_k_tensor], dim=1)

        # --- 合并 ---
        G = torch.cat([G_box_batched, G_ind_batched, G_fac], dim=1)
        h = torch.cat([h_box_batched, h_ind, h_fac], dim=1)
        
        return G, h