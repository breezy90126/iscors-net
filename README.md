# iSCORS 快慢兩段分析（iscors-net）

對 Zenodo 的 iSCORS COBRI 影片（Hsiao et al. 2024，record 11182995）做以下分析：iPSF-kernel CONTIN 反推 P(D)、Wiener 快慢帶分離、模擬對照、四頻帶 q 測試、DDM 確認。
結論是：核內的快慢兩段是兩個弛豫時間（約 2 ms 與 35 ms），不是兩個擴散係數，因為兩個速率幾乎不隨 q 變。

這個 repo 只保留推論鏈上用得到的程式。一個套件 `iscors/`，一本端到端 notebook，一個 CLI；有 GPU 用 CuPy，沒有就用 numpy。

## 三條線（三個分支）

| 分支 | 內容 |
|---|---|
| `main`（這裡） | CONTIN → q 驗證推論鏈，加上單一 D* γ/α 的 deliverable |
| [`line/deep-learning`](https://github.com/breezy90126/iscors-net/tree/line/deep-learning) | 深度學習線：U-Net／PISSL、訓練腳本、STICS／χ4（含原 PR #1） |
| [`line/pca`](https://github.com/breezy90126/iscors-net/tree/line/pca) | 經典 γ/α 擬合 + GEVD／PCA／ICA 分解 + Gradio／Hugging Face Space（`app.py`） |

另外三個 tag 保存舊的開發歷史：`archive/inference-dev-2026-12-09`、`archive/ot-probe`、`archive/hf-space`。

## 推論鏈與對應程式

| 步驟 | 回答的問題 | 程式 |
|---|---|---|
| 前處理 | 2×2 binning、÷時間中位數、÷σ=4 px 模糊；漂移用 W=1501 的 boxcar 高通 | `data.py`、`movie.preprocess_`、`movie.highpass_video_` |
| D9：P(D) | 修正有限長度、白噪聲、漂移三種偏差後，整核 P(D) 有兩個峰 | `ipsf_kernel.py`（kernel、`invert_kernel`）、`contin.py`、`Run.whole_pd` |
| D11：Wiener | 由擬合導出快／慢帶濾波器，得到快群比例圖與動畫 | `wiener.py`、`Run.wiener` |
| A：模擬對照 | fBm 做不出雙峰；侷限擴散、結合/解離做得出來，所以要看 q | `controls.py`、`Run.controls` |
| B0／B：q 測試 | 四個 q 頻帶：每帶兩群擬合、ν、f 趨勢、聯合擬合（Q1–Q4），加延伸擬合（D q²+k、Γ∝q^ν） | `movie.py`（頻帶、曲線）、`qtest.py`、`models.py`、`Run.qtest_sim`、`Run.qtest_real` |
| DDM | 不經 iPSF kernel，直接量每個 \|q\| 環的 Γ(q) | `ddm.py`、`Run.ddm` |
| 總表 | 所有判定與數字，寫進 `summary.md`／`results.json` | `pipeline.summary_markdown` |

`xpu.py` 是陣列後端，有 CUDA GPU 時用 CuPy，否則用 numpy，演算法相同。模型擬合留在 CPU，用多核平行。

## 單一 D* 的 γ/α 擬合與 GEVD/ICA（保留）

`iscors_gamma_alpha_deliverable.ipynb` 是較早的經典逐 pixel 分析：擬合 G(τ) = A / (1 + γτ^α)，得到單一 D*（1/γ）與 α 地圖，用來重現論文，另外做可靠度軸（GEVD）、ICA 分解，並附 Gradio 檢視器。用到的模組是 `iscors/gamma_alpha.py`（GPU 批次擬合與串流 ACF，需要 torch）和 `iscors/gamma_alpha_ref.py`（scipy 的 CPU 參考實作）。
這本 notebook 不在上面的 P(D)／q 推論鏈裡，但它是「單一 D* 不夠」這個出發點的對照組。它需要的套件（torch、scikit-learn、gradio、h5py）會在 notebook 第一格安裝。

## 怎麼跑

**Colab（建議）**：開 `iscors_pipeline.ipynb`，執行階段選 T4 GPU，然後全部執行。資料會自動下載。2026-12-09 在 T4 上主流程約 25 分鐘，加上動畫與 DDM 約 40 分鐘；純 CPU 會慢上數倍。

**命令列**：

```bash
pip install -r requirements.txt          # GPU 另裝 cupy-cuda12x
python -m iscors run --out iscors_out    # 全部步驟（有 GPU 就用）
python -m iscors run --cpu --quick       # CPU 試跑，約 10 分鐘
python -m iscors run --video COBRI_rarw_video.tif --steps qtest_real,ddm
python -m iscors verify-t4               # 用 T4 存下的頻帶曲線重算，對照 T4 數字（CPU，約 30 秒，不需要影片）
python tests/test_core.py                # numpy 單元檢查
```

在 Python 裡也可以一步一步跑：`r = Run(Config(out_dir='out')); r.setup(); r.load(); r.qtest_real(); ...`，所有參數見 `pipeline.Config`。

## 可重現性（對照 2026-12-09 的 T4 執行）

`reference/T4_2026-12-09/` 是那次執行的 `results.json`、`summary.md`、`log.txt`、`band_curves.npz`、`ext_fits.json`、`ddm_results.json` 和主要圖檔。

- `python -m iscors verify-t4` 用 `band_curves.npz` 在 CPU 重算以下項目：每帶兩群擬合與 SE、ν_slow／ν_fast、f 趨勢、五模型聯合擬合、Q1–Q4、延伸擬合、Wiener 濾波器（white、純度），以及 DDM 的 Γ(q) 判讀。**79/79 個數字與 T4 一致**（rtol 1e‑4）。擬合固定種子，所以結果確定。
- 整理過程中，新套件和原本的 `utils/twostage.py`、`scripts/twostage_contin_control.py` 在同一組合成輸入上逐位相同：頻帶曲線、q 測試的 χ²、A 部分的曲線、CONTIN、像素數校正都一樣。
- 需要影片或亂數模擬的部分（A、B0、C、頻帶曲線本身、DDM 環曲線）要重跑整條流程。模擬在 GPU 上用 CuPy 的亂數，所以個別實現和 CPU 不同，但統計上相同。GPU 與 CPU 在同一輸入上的差異約 1e‑6（float32），setup 會自動比一次。

## 限制

- iPSF 是 scalar 模型。有實測或向量 iPSF 時，用 `Config(ipsf_npz=...)` 載入（npz：`ipsf[nz,H,W]`、`z`、`pixel_size`）。q 測試看的是頻帶之間的相對變化，對 iPSF 的整體尺度不敏感。
- 每個 pixel 只有約 0.7 s 有效錄影，所以 P(D) 只在 ROI 或整核層級可靠，不做逐 pixel 的 D 地圖。
- 目前只分析了一顆細胞、一支影片。

## 拿掉了什麼

以下程式不在目前的推論鏈上，沒有放進這個 repo。舊分支已整理成 tag，需要時可用 `git push origin <tag>:refs/heads/<名稱>` 重建分支：

- 深度學習線（U-Net、PISSL、訓練腳本、STICS/χ4）：分支 `line/deep-learning`；ot_probe／χ4 探測：tag `archive/ot-probe`；Gradio／Hugging Face Space 版：分支 `line/pca`。
- one-shot 診斷 D1–D10 的 notebook 產生器、舊版 D11 補丁、D6b／D7／D8／D10 補丁、subdiffusion 單獨對照（已併入 A 部分的 fBm）、Laplace／finite-T 的 α 投影實驗：tag `archive/inference-dev-2026-12-09`（原 PR #2 的分支，含所有開發歷史）。
- 所有 `patch_*.py` 補丁格：內容已併入 `wiener.py`（影片）、`ddm.py`（DDM）和 `Run.qtest_real`（延伸擬合）。
