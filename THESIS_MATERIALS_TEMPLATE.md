# 本科畢業論文素材（可直接改寫）

## 1. 方法概述
本研究採用 **PPO + 可微凸優化（QP）層** 的投資組合決策框架：**不使用 LLM**。PPO 的 actor 輸出理想權重，QP 層將其投影至滿足權重上下界、產業暴露與**三維因子暴露**等線性不等式約束的可行域，以兼顧學習彈性與風格／風險可控性。

**資料來源**：公開資料集 [FNSPID](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) 經官方 [`preprocess.py`](https://github.com/Zdong104/FNSPID_Financial_News_Dataset/blob/main/data_processor/preprocess.py) 處理後之 **`stock_price_data_preprocessed`**（日線、UTC 對齊）。本研究**僅截取 2021–2023 年**交易日，**不使用**新聞文本、摘要、`score_by_gpt.py` 或 `gpt_sentiment_price_news_integrate`。

**因子定義**（均由日線收盤價與成交量計算，寫入 `dataset.npz` 之 `factor_matrix`，維度 **K=3**；`features` 與其維度一致，另在環境中拼接基準權重形成觀測）：
1. **動量（Momentum）**：20 日累積報酬 \(P_{i,t}/P_{i,t-20}-1\)。
2. **流動性（Liquidity）**：\(\log(1+\text{AvgDollarVol}_{20})\)，其中 \(\text{AvgDollarVol}_{20}\) 為過去 20 日 \(收盘价\times成交量\) 之算術平均。
3. **波動率（Volatility）**：過去 20 日日報酬之滾動標準差。

基準組合權重為各日「20 日平均成交金額」截面加權並正規化和為 1（與常見流動性加權指數 spirit 一致）。產業矩陣可選由外部 `Symbol`+`GICS Sector` CSV 注入，否則退化为單一未知產業。

## 2. 模型流程
1. 由每檔之三因子、當日基準權重組成環境觀測（每檔 4 維：3 因子 + 1 基準權重）。
2. PPO actor 輸出理想權重向量。
3. QP 層在滿足約束下求解與理想權重最接近的可行權重。
4. 以超額收益、波動懲罰與交易成本作為報酬訓練 PPO。

## 3. 實驗設定
- **資料**：FNSPID `stock_price_data_preprocessed`；`prepare_dataset_fnspid.py` 產出 `dataset.npz`（預設 **2021-01-01 至 2023-12-31**）。
- **時間截面**：與 `dataset.npz` 內 `dates` 一致。
- **訓練／驗證／測試劃分**：依 `dates` **時間順序**連續切分 **70% / 15% / 15%**（`dataset_splits.py`；`python dataset_splits.py --data_dir ./processed_data` 可列印實際起訖日）。**非**曆年切分。
- **對照組**：`PPO`（推論時關閉 QP）、`PPO+QP`（推論時啟用 QP）。**不包含** LLM 條件訊號。
- Seeds：例如 42、43。

## 4. 評估指標
- 年化超額收益、年化超額波動、超額夏普、最大回撤、平均換手率、約束飽和率（驗證／測試可分開報告）。

## 5. 主要結果（待填）
請將 `runs_compact/compact_metrics.csv`（`split`= `val`／`test`）與 `mean_excess_sharpe.png` 整理至此。

## 6. 討論（可直接擴寫）
- QP 層對因子暴露與產業暴露的實際束縛效果。
- 三因子（動量、流動性、波動率）在 2021–2023 樣本期內是否呈現穩定的風格解釋力。
- 驗證集與測試集表現差異與過擬合／樣本末期市場體制之關係。
- 限制：資料窗口、股票數上限、產業標籤可取得性、未納入交易成本細部模型等。
