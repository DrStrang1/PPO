# PPO + 可微 QP 層：約束投資組合強化學習

以 **近端策略優化（PPO）** 為決策核心，在 Actor 網路中結合 **截面自注意力（Multi-Head Self-Attention）** 與 **可微二次規劃（QP，qpth）**，將神經網路輸出的理想權重投影到滿足**單檔上界、行業暴露、因子暴露**與**權重和為 1** 的可行域。標的數 `N`、特徵維度與因子數 `K` 皆由 `dataset.npz` 自動推斷，無需寫死維度。

本倉庫對應學位論文方向：**資料以 [FNSPID](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) 公開價量為主（可截取標普 500 成分、2021–2023 等區間）**；預設實驗**不使用新聞文本與 LLM**，僅用預處理後之日線 OHLCV。

---

## 目錄

1. [方法概述](#方法概述)  
2. [專案結構](#專案結構)  
3. [環境與依賴](#環境與依賴)  
4. [資料流程](#資料流程)  
5. [`dataset.npz` 欄位說明](#datasetnpz-欄位說明)  
6. [訓練／驗證／測試](#訓練驗證測試)  
7. [精簡實驗腳本](#精簡實驗腳本)  
8. [命令列參數摘要](#命令列參數摘要)  
9. [可選：LLM 條件訊號](#可選llm-條件訊號)  
10. [其他資料腳本（備用）](#其他資料腳本備用)  
11. [授權與引用](#授權與引用)  

---

## 方法概述

| 模組 | 檔案 | 說明 |
|------|------|------|
| 環境 | `portfolio_env.py` | 觀測為每檔 **因子特徵 + 當日基準權重** 展平；報酬含超額收益、波動懲罰與換手成本。 |
| Actor | `network_3_6.py` | `SimplifiedAttentionBlock`（`nn.MultiheadAttention`）→ MLP → 輸出理想權重；`ConstrainedActor` 於推論時接 **qpth `QPFunction`**。 |
| QP 約束 | `constraints_3_6.py` | `QPMatrixBuilder` 組裝 \( \min \|w - w_{\text{ideal}}\|^2 \) s.t. 盒約束、\(\|I^\top w - B\|\)、\(\|F^\top w - P\|\) 等線性不等式。 |
| PPO | `my_ppo_3_6.py` | Actor-Critic、GAE 風格回報、剪裁目標；rollout 階段對環境動作使用 **softmax 可行化**，驗證／測試可開 **QP 硬投影**。 |
| 入口 | `main_3_6.py` | 載入 `DataLoader`、建立 `QPMatrixBuilder`、train / val / test 與指標 JSON。 |

**三因子（`features` 與 `factor_matrix` 對齊，預設 K=3）**（見 `prepare_dataset_fnspid.py` 註解）：

1. **動量**：20 日報酬 \(P_t/P_{t-20}-1\)  
2. **流動性**：\(\log(1+\text{20 日平均成交金額})\)，金額 = 收盤 × 成交量  
3. **波動率**：20 日日報酬滾動標準差  

基準權重為各日 **20 日平均成交金額** 截面加權並正規化和為 1。

---

## 專案結構

```
├── main_3_6.py              # 訓練／驗證／測試主程式
├── arguments.py             # CLI 與預設超參、QP 半徑、資料比例切分
├── dataset_splits.py        # 依 npz 內 dates 做 70%/15%/15% 連續切分
├── data_processor.py        # 讀取 dataset.npz
├── portfolio_env.py         # Gymnasium 環境
├── network_3_6.py           # Attention + Actor + QP 層
├── constraints_3_6.py     # QP 矩陣構建
├── my_ppo_3_6.py            # PPO 演算法
├── run_compact_experiments.py  # PPO vs PPO+QP 批次實驗
├── download_fnspid_stock_zip.py # 自 Hugging Face 下載 FNSPID 股價 zip
├── prepare_dataset_fnspid.py    # FNSPID preprocessed CSV → dataset.npz
├── prepare_dataset_sp500.py     # （備用）Yahoo S&P500
├── prepare_dataset_2022.py
├── rebuild_full_dataset.py
├── llm/                     # 可選 LLM 嵌入（預設關閉）
├── THESIS_MATERIALS_TEMPLATE.md # 論文素材條列模板
└── README.md                # 本說明
```

---

## 環境與依賴

建議 Python **3.10+**，並安裝 [PyTorch](https://pytorch.org/)（需與本機 CUDA 版本對齊若使用 GPU）。

```bash
pip install torch gymnasium numpy pandas tqdm qpth threadpoolctl matplotlib
# 下載 FNSPID zip
pip install huggingface_hub
```

可選：`pip install -r requirements.txt`（見本倉庫 `requirements.txt`）。

---

## 資料流程

### 1）下載 FNSPID 股價壓縮包

```bash
python download_fnspid_stock_zip.py --out_dir ./fnspid_raw
```

資料來源：[Hugging Face `Zihan1004/FNSPID`](https://huggingface.co/datasets/Zihan1004/FNSPID)（請遵守其授權與引用要求）。

### 2）官方 `preprocess.py`（在 FNSPID 專案內）

將 raw 股價解壓至官方 `data_processor/stock_price_data_raw/`，執行官方 `preprocess.py` 得到 `stock_price_data_preprocessed/`（日線、UTC）。若僅關心 2021–2023，可在建 npz 時用 `--start_date` / `--end_date` 截取，無須重跑全歷史。

### 3）建 `dataset.npz`

僅需 **preprocessed 價量目錄**；成分範圍由你放入的 CSV 檔名集合決定（例如只保留標普 500 的 ticker 檔即可對齊「標普 500 子集」）。

```bash
python prepare_dataset_fnspid.py \
  --price_dir /path/to/stock_price_data_preprocessed \
  --data_dir ./processed_data \
  --start_date 2021-01-01 \
  --end_date 2023-12-31 \
  --max_stocks 0 \
  --min_valid_ratio 0.7 \
  --sector_csv /path/to/sp500_constituents.csv
```

`--sector_csv` 可選：含 `Symbol` 與 `GICS Sector`（或 `sector`）時可建完整產業矩陣；否則退化为單一產業欄。

### 4）預覽訓練／驗證／測試日期

```bash
python dataset_splits.py --data_dir ./processed_data --train_ratio 0.7 --val_ratio 0.15
```

---

## `dataset.npz` 欄位說明

| 鍵名 | 形狀 | 說明 |
|------|------|------|
| `features` | (T, N, F_raw) | 每檔 F_raw 維因子（預設 3） |
| `returns` | (T, N) | 日報酬 |
| `benchmark_weights` | (T, N) | 基準權重（已正規化） |
| `factor_matrix` | (T, N, K) | 與 QP 因子暴露一致，預設 K=3 |
| `industry_exposure` | (T, J) | 基準產業暴露 |
| `factor_exposure` | (T, K) | 基準因子暴露 |
| `industry_matrix` | (N, J) | 產業 one-hot 或聚合矩陣 |
| `dates` | (T,) | 交易日字串 `YYYY-MM-DD` |

環境觀測維度：**每檔 F_raw + 1（當日基準權重）**，即 `DataLoader.N_features = F_raw + 1`。

---

## 訓練／驗證／測試

預設依 `dates` **時間順序連續**切分 **70% / 15% / 15%**（非曆年硬切）。若要手動指定六個邊界日，加 `--manual_date_split` 並傳入六個 `--*_start_date` / `--*_end_date`。

```bash
# 訓練（並定期寫入 ./ppo_actor.pth）
python main_3_6.py --mode train --data_dir ./processed_data --seed 42

python main_3_6.py --mode val --data_dir ./processed_data \
  --actor_model ./ppo_actor.pth --result_path ./runs/val_metrics.json

python main_3_6.py --mode test --data_dir ./processed_data \
  --actor_model ./ppo_actor.pth --result_path ./runs/test_metrics.json
```

- **PPO+QP（推論開 QP）**：預設於 val/test 使用 QP；訓練 rollout 仍為 softmax 路徑（見 `my_ppo_3_6.py` 模組說明）。  
- **純 PPO 對照（推論關 QP）**：加上 `--disable_qp_inference`。

QP 相關超參（亦可用於靈敏度實驗）：

- `--w_max`（預設 `0.002`）  
- `--industry_exposure_radius`（預設 `0.02`）  
- `--factor_exposure_radius`（預設 `0.8`）  

---

## 精簡實驗腳本

兩組：**ppo**（`--disable_qp_inference`）與 **ppo_qp**（推論開 QP），多 seed，輸出 CSV 與柱狀圖。

```bash
python run_compact_experiments.py --data_dir ./processed_data --seeds 42,43
```

輸出目錄預設 `./runs_compact/`（`compact_metrics.csv`、`mean_excess_sharpe.png`、各組權重與 JSON）。

---

## 命令列參數摘要

完整定義見 `arguments.py`。常用項：

| 參數 | 預設 | 說明 |
|------|------|------|
| `--mode` | train | `train` / `val` / `test` |
| `--data_dir` | ./processed_data | 含 `dataset.npz` |
| `--manual_date_split` | 關 | 開啟則使用手動六日期 |
| `--train_ratio` / `--val_ratio` | 0.7 / 0.15 | 比例切分（其餘為 test） |
| `--num_envs` | 8 | 平行環境數（train） |
| `--timesteps_per_batch` | 4096 | 每迭代採樣步數 |
| `--n_iterations` | 120 | 迭代次數 |
| `--lr` | 5e-5 | 學習率 |
| `--disable_qp_inference` | 關 | val/test 時關閉 QP |

---

## 可選：LLM 條件訊號

畢設預設**不啟用**。若研究擴充，可於 `main_3_6.py` 使用 `--use_llm_signal`，並配置 `llm/` 與環境變數（見 `llm/config.py`、`llm/factory.py`）。`run_compact_experiments.py` 預設不帶 LLM 對照組。

---

## 其他資料腳本（備用）

| 腳本 | 用途 |
|------|------|
| `prepare_dataset_sp500.py` | 以 Yahoo Finance 拉取 S&P 500 宇宙（需 yfinance 等） |
| `rebuild_full_dataset.py` | yfinance 重建示例區間 |
| `prepare_dataset_2022.py` | 自既有 npz 截取 2022 小集 |

---

## 授權與引用

- **FNSPID**：請遵循 [FNSPID GitHub](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) 與 Hugging Face 資料頁之授權與論文引用格式。  
- 本倉庫程式碼若另開授權，請於上層 `LICENSE` 檔補充（目前若無檔案，預設為作者保留所有權利；歡迎自行加入 MIT／Apache-2.0 等）。

---

## 常見問題

**為何 `obs_dim` 必須整除 `N`？**  
Actor 將展平觀測還原為 `(batch, N, n_features)`；若與 `PortfolioEnv` 的 `F_features` 或 `DataLoader.N_features` 不一致，`FeedForwardNN` 會拋錯以避免靜默錯維。

**為何訓練時未每一步走 QP？**  
目前實作在 rollout 使用 Gaussian + softmax 以配合標準 PPO 對數機率；推論階段可開 QP 做硬約束對照，與論文「訓練／部署」分工敘述一致。若需訓練期端到端 QP 梯度，屬進階改動範圍。

---

若本說明與程式不一致，以原始碼與 `arguments.py` 為準。

---

## 附錄：首次推送到 GitHub 倉庫 `PPO`

本機已完成 **initial commit**。請在 GitHub 網頁建立**空倉庫**（名稱建議 `PPO`，不要勾選自動加入 README），然後在專案根目錄執行（將 `YOUR_USER` 換成你的 GitHub 使用者名）：

```bash
cd /path/to/thesis1   # 或本倉庫根目錄
git branch -M main
git remote add origin https://github.com/YOUR_USER/PPO.git
git push -u origin main
```

若使用 SSH：

```bash
git remote add origin git@github.com:YOUR_USER/PPO.git
git push -u origin main
```

若已安裝 [GitHub CLI](https://cli.github.com/) 且已 `gh auth login`，可一行建立並推送：

```bash
gh repo create PPO --public --source=. --remote=origin --push
```

推送前可視需要修改本倉庫的 `git config user.name` / `user.email`（目前僅為完成 commit 所設的本地占位）。
