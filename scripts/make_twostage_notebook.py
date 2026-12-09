"""Build iscors_twostage_q_test.ipynb (one Colab run: all two-stage-decay controls + q test).

    python scripts/make_twostage_notebook.py
"""
import json
import os

CELLS = []


def md(s):
    CELLS.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n').splitlines(True)))


def code(s):
    CELLS.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[],
                      source=s.strip('\n').splitlines(True)))


# ─────────────────────────────── intro ───────────────────────────────
md(r"""
# iSCORS：「兩段式衰減」模型全部測完 —— 侷限擴散、結合/解離、subdiffusion、q 依賴性（GPU 版）

**先切到 GPU：** `執行階段 → 變更執行階段類型 → T4 GPU`（或 L4 / A100）。沒有 GPU 也能跑，會自動退回 CPU（numpy），結果相同、只是比較慢。

**一次跑完**（Colab：`執行階段 → 全部執行`）。只需要同意掛載 Google Drive；資料自動從 Zenodo 下載
（Hsiao et al. 2024，record 11182995，和 one-shot 診斷同一份；Drive 上已有 `iscors_test/iSCORS_map_analysis.zip` 就直接用）。
所有圖、log、`results.json`、`summary.md` 存到 Drive 的 `OUT_DIR`，最後一格會打包成 zip 下載。

## 要回答的問題
CONTIN（iPSF kernel，去漂移後）給兩個峰：快 ≈ 5、慢 ≈ 0.26 µm²/s。單一 fBm subdiffusion 已經證明做不出這個樣子
（`docs/subdiff_control_2026-12-08`，0/36）。但還有其他**單一物種、本身就會給兩段式 G(τ)** 的模型：

| 模型 | F(q,t) | 衰減速率對 q 的依賴 |
|---|---|---|
| **兩群獨立擴散**（假說） | f e^{−D_f q²t} + (1−f) e^{−D_s q²t} | 兩個速率都 ∝ q²；快群比例 f 與 q 無關 |
| **fBm subdiffusion** | exp(−q² K t^α) | 速率 ∝ q^{2/α}（α=0.5 → q⁴） |
| **侷限（籠子）擴散 + 逃逸** | exp(−q²σ²(1−e^{−tD_c/σ²})) · e^{−D_L q² t} | 快段振幅 1−e^{−q²σ²} 隨 q 變；快段速率由籠子大小決定、不是 q² |
| **結合/解離交換**（束縛態不動） | 2×2 反應–擴散 | 慢段由 k_off 決定（∝ q⁰）；低 q 時速率趨向 k_on+k_off |

一個 pixel 同時看到 iPSF 的所有 q，所以這裡把影片**在空間頻率上切成 4 個頻帶**（|q| ≈ 5.5、7.5、9.5、11.5 rad/µm 的高斯環），
每個頻帶有自己的 iPSF kernel（S_b = S_iPSF · P² · H_b²，P = 前處理的空間高通）。在每個頻帶用 iPSF kernel 換算成 D：
**真正的兩群 → 每個頻帶的 D_fast、D_slow 都一樣**（速率 ∝ q²）；其他模型 → D 隨頻帶系統性移動。

## 三個部分
| 部分 | 做什麼 | 資料 |
|---|---|---|
| **A** | 侷限擴散、結合/解離、fBm（都先擬合到「像資料」的參數）經過**同一條 D9 CONTIN**：會不會也變成我們的雙峰？ | 模擬（逐 pixel 高斯過程，噪聲 = 真實 ROI） |
| **B** | q 依賴性測試。先在**合成影片**上跑一次（每個模型），確認測試分得開；再跑**真實影片** | 模擬影片 + Zenodo 影片 |
| **C** | 真實影片整核 ROI 曲線的模型比較（D12 補完：兩群 vs fBm vs 侷限 vs 交換 vs 單一布朗） | Zenodo 影片 |

## 判定標準（先寫死，跑完自動填表）
「SE」= 標準誤；ν = 速率對 q 的指數（Γ ∝ q^ν）。ΔBIC = BIC(替代模型) − BIC(兩群)，若最佳模型的 χ²_red > 1，先把噪聲放大 √χ²_red 再算。

| 代號 | 檢驗 | PASS（支持兩群） | FAIL | INCONCLUSIVE |
|---|---|---|---|---|
| A0 | 正對照：兩群模擬做出「像我們的雙峰」 | ≥ 40% 的種子 | < 40%（標準太嚴，A 部分不可信） | — |
| A1–A3 | fBm / 侷限 / 交換 能否做出同樣的雙峰 | matched < 25% 且掃描每格 < 50% | 做得出來（→ 只靠整核 CONTIN 排除不了，要看 B） | — |
| B0 | 測試本身有效（模擬影片） | 兩群影片 OVERALL 不是 FAIL，且每個替代模型影片 OVERALL = FAIL | 否則 B 的真實資料判定不可信 | — |
| Q1 | 慢群速率 ∝ q²：ν_slow | \|ν−2\| ≤ 2SE 且 SE ≤ 0.3 | \|ν−2\| > 2SE 且 > 0.3 | SE > 0.3 |
| Q2 | 快群速率 ∝ q²：ν_fast | 同上 | 同上 | 同上 |
| Q3 | 快群比例 f 與 q 無關（每 decade q² 的斜率） | \|斜率\| ≤ 2SE 且 SE ≤ 0.1 | \|斜率\| > 2SE 且 > 0.15 | SE > 0.1 |
| Q4 | 4 頻帶聯合擬合（共用物理參數） | 所有替代模型 ΔBIC > +10 | 任一替代模型 ΔBIC < −10 | 其他 |
| Q | **OVERALL（兩群）** | Q1–Q4 全 PASS | 任一 FAIL | 其他 |
| C | 整核曲線模型比較 | 所有替代模型 ΔBIC > +10 | 任一 < −10 | 其他 |

**解讀**：Q PASS ＝ 兩群獨立擴散是唯一和 q 依賴性相符的模型；Q1 FAIL 且 ν_slow ≈ 0 → 慢段是籠子/解離（與 q 無關）；
ν > 2 → subdiffusion 類。A 部分只回答「整核 CONTIN 的形狀能不能單獨排除它」。

**GPU 做什麼**（CuPy，`utils/xpu.py`）：合成影片、前處理（時間中位數 + 高斯模糊）、頻帶濾波、去漂移、ROI 的 ACF 累加、
A 部分的逐 pixel 模擬，以及**批次 CONTIN**（所有模擬一次反演）。模型擬合陣列很小、呼叫很多，留在 CPU，改成多核平行。
同一份輸入下，GPU 和 CPU 路徑是同一套演算法：本機驗證 numpy 路徑與原版的差在 1e‑7（曲線）、1e‑11（CONTIN），
q 測試的數字與判定完全相同；第一個計算格會在你的 GPU 上再比一次 GPU vs CPU。模擬的亂數在 GPU 上由 CuPy 產生，
所以模擬的「個別實現」和 CPU 版不同，但統計上相同。

**時間（估計，尚未在 Colab GPU 上實測）**：T4 GPU 約 25–35 分鐘（A ≈ 3、B 模擬 ≈ 6、下載＋讀影片 ≈ 10–15、B/C 真實 ≈ 5）；
純 CPU 約 60–80 分鐘。讀影片是 I/O，GPU 加速不了；Drive 上已有 zip 會快很多。`QUICK = True` 約 10 分鐘（只用來試跑）。
記憶體：讀 5000 幀 × 320² 約 2 GB，頻帶處理再 2 GB；一般 Colab（12 GB）夠。
""")

# ─────────────────────────────── setup ───────────────────────────────
code(r"""
# ── setup: Drive, repo, deps ──
import os, sys, subprocess, time, json, math, gc, zipfile, shutil
try:
    from google.colab import drive; drive.mount('/content/drive', force_remount=False)
    IN_COLAB = True
except Exception:
    IN_COLAB = False
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tifffile'], check=False)
try:
    HAS_NVIDIA = subprocess.run(['nvidia-smi'], capture_output=True).returncode == 0
except FileNotFoundError:
    HAS_NVIDIA = False
if HAS_NVIDIA:
    try:
        import cupy  # noqa: F401  (preinstalled on Colab GPU runtimes)
    except Exception:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'cupy-cuda12x'], check=False)

REPO_DIR = '/content/iscors-net' if IN_COLAB else os.path.abspath('.')
BRANCH   = 'claude/project-thread-g1ct9j'          # change to 'main' after the PR is merged
if IN_COLAB:
    if os.path.isdir(REPO_DIR):
        for c in (['fetch', 'origin', BRANCH], ['checkout', BRANCH], ['pull', '-q', 'origin', BRANCH]):
            subprocess.run(['git', '-C', REPO_DIR] + c, check=False)
    else:
        subprocess.run(['git', 'clone', '-q', '--branch', BRANCH,
                        'https://github.com/breezy90126/iscors-net.git', REPO_DIR], check=True)
for p in (REPO_DIR, os.path.join(REPO_DIR, 'scripts')):
    if p not in sys.path: sys.path.insert(0, p)
os.chdir(REPO_DIR)

import importlib, numpy as np, matplotlib.pyplot as plt, tifffile
from scipy.ndimage import binary_erosion, zoom
import utils.ipsf_kernel as ik; importlib.reload(ik)
import utils.xpu as xpu
import utils.twostage as ts; importlib.reload(ts)
print('backend:', xpu.info())
print('repo', REPO_DIR, '@', subprocess.run(['git', '-C', REPO_DIR, 'log', '-1', '--format=%h %s'],
                                           capture_output=True, text=True).stdout.strip())
""")

code(r"""
# ── config (EDIT if needed) ──
QUICK = False                  # True: ~10 min smoke run (fewer seeds, small synthetic movies)
USE_GPU = True                 # False: force the CPU (numpy) path

OUT_DIR = '/content/drive/MyDrive/iscors_test/twostage_q_test/' + time.strftime('%Y%m%d_%H%M')
if not IN_COLAB: OUT_DIR = os.path.abspath('twostage_out_' + time.strftime('%Y%m%d_%H%M'))

# data (same as iscors_one_shot_diagnostics.ipynb)
DATA_URL    = 'https://zenodo.org/records/11182995/files/iSCORS_map_analysis.zip?download=1'
DRIVE_ZIP   = '/content/drive/MyDrive/iscors_test/iSCORS_map_analysis.zip'
LOCAL_ZIP   = '/content/iSCORS_map_analysis.zip'
EXTRACT_DIR = '/content/real_data'
VIDEO_FNAME = 'COBRI_rarw_video.tif'
MASK_PATH   = 'data/condensation_mask.tif'
N_FRAMES, START_FRAME, BIN_FACTOR = 5000, 0, 2

# acquisition / optics (paper Methods; identical to D6/D9)
FRAME_RATE_HZ = 5000.0; DT = 1.0 / FRAME_RATE_HZ
CAM_PIXEL_NM, OBJ_NA, WAVELENGTH_NM, N_MEDIUM = 42.0, 1.49, 660.0, 1.38
GEOMETRY  = 'transmission'
IPSF_Z_NM = (-300, -150, 0, 150, 300)
IPSF_NPZ  = None               # measured/vector iPSF stack (scripts/export_ipsf_stack.py); None = scalar model
PRE_SIGMA_PX = 4.0             # preprocess(): frame / gaussian_filter(frame, 4)  -> spatial high-pass in the kernel
HP_W = 1501                    # D9 drift high-pass (centred boxcar, frames)

# lags: D9's RECON_TAUS + longer lags so the slow population decays inside the window in every band
RECON_TAUS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128)
TAUS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
LAMBDAS = (1e-4, 1e-3, 1e-2)

# q bands: Gaussian annuli in |q| (rad/um): (name, centre, width). 'all' = no band filter.
BANDS = [('all', None, None), ('q5.5', 5.5, 1.0), ('q7.5', 7.5, 1.0), ('q9.5', 9.5, 1.0), ('q11.5', 11.5, 1.0)]
ERODE_PX = 20                  # band filters mix pixels over ~1/width ~ 1 um: stay this far inside the nucleus
N_SIDE = 4                     # 4x4 spatial blocks for the jackknife noise

# simulations
PROCS = os.cpu_count() or 2    # CPU processes for the model fits (and part A when there is no GPU)
xpu.set_gpu(USE_GPU)
log_backend = xpu.info()
A_SEEDS, A_SCAN_SEEDS = (3, 1) if QUICK else (12, 4)
SIM_N, SIM_SEEDS = (96, 1) if QUICK else (160, 2)
SIM_WHITE = 0.12

REAL = dict(slow=0.255, fast=5.12)          # D9, filtered nucleus (test_results_2026-11-21.md)
TWOPOP = dict(kind='twopop', Df=5.0, Ds=0.26, f=0.4)

os.makedirs(OUT_DIR, exist_ok=True)
_LOG = open(os.path.join(OUT_DIR, 'log.txt'), 'a')
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); _LOG.write(s + '\n'); _LOG.flush()
def savefig(name):
    fn = os.path.join(OUT_DIR, name); plt.savefig(fn, dpi=130, bbox_inches='tight'); plt.show(); log('[fig]', fn)
RESULT = dict(config=dict(QUICK=QUICK, TAUS=TAUS, BANDS=BANDS, HP_W=HP_W, ERODE_PX=ERODE_PX, PRE_SIGMA_PX=PRE_SIGMA_PX,
                          SIM_N=SIM_N, SIM_SEEDS=SIM_SEEDS, A_SEEDS=A_SEEDS, IPSF_NPZ=IPSF_NPZ))
def save_results():
    json.dump(RESULT, open(os.path.join(OUT_DIR, 'results.json'), 'w'), indent=1,
              default=lambda o: o.tolist() if hasattr(o, 'tolist') else (float(o) if isinstance(o, np.floating) else str(o)))

# iPSF spectrum (exact per mode) and one Pipe per band (+ the D9-identical all-q pipe for part C)
px_m = CAM_PIXEL_NM * 1e-9
if IPSF_NPZ:
    _stack, _zs, px_m = ik.load_ipsf_npz(IPSF_NPZ)
else:
    _stack = ik.scalar_ipsf_stack([z * 1e-9 for z in IPSF_Z_NM], n_pix=256, pixel_size=px_m,
                                  wavelength=WAVELENGTH_NM * 1e-9, NA=OBJ_NA, n_medium=N_MEDIUM, geometry=GEOMETRY)
Q2X, SX = ik.ipsf_spectrum(_stack, px_m, bin_factor=BIN_FACTOR)
PIX_BIN_M = px_m * BIN_FACTOR
T_EFF = N_FRAMES - 2 * (HP_W // 2)
BSPEC = ts.band_spectra(Q2X, SX, BANDS, PRE_SIGMA_PX, PIX_BIN_M)
PIPES = {n: ts.Pipe(TAUS, T_EFF, DT, q, s, hp_W=HP_W) for n, q, s in BSPEC}
BNAMES = [b[0] for b in BANDS if b[1] is not None]
D_UM = ik.d_grid(TAUS, DT, PIPES['all'].q2_eff_um * 1e12, n=80, pad=10.0) * 1e12
for n in PIPES:
    log(f'band {n:>6s}: q_eff = {math.sqrt(PIPES[n].q2_eff_um):.2f} rad/um')
log(f'(without the preprocessing high-pass the all-q q_eff would be {math.sqrt(ik.effective_q2(Q2X, SX)) * 1e-6:.2f}; '
    'D9 used that, so absolute D here are ~(ratio)^2 lower)')
OPT = dict(cam_px_m=px_m, bin_factor=BIN_FACTOR, wavelength=WAVELENGTH_NM * 1e-9, NA=OBJ_NA, n_medium=N_MEDIUM,
           z_list=[z * 1e-9 for z in IPSF_Z_NM], geometry=GEOMETRY)
RESULT['config']['backend'] = log_backend
log('backend:', log_backend, '| CPU processes:', PROCS)
log('OUT_DIR =', OUT_DIR)

# GPU vs CPU on the same input (only when a GPU is in use): preprocessing, band curves, batched CONTIN
if xpu.on_gpu():
    _m = TWOPOP
    _q2d, _S2d = ts.ipsf_2d_spectrum(48, px_m, BIN_FACTOR, WAVELENGTH_NM * 1e-9, OBJ_NA, N_MEDIUM, OPT['z_list'])
    xpu.set_gpu(False); _v, _ = ts.synth_movie(_m, _q2d, _S2d, 3000, DT, np.random.default_rng(0)); xpu.set_gpu(True)
    _mask = np.zeros((48, 48), bool); _mask[6:-6, 6:-6] = True
    _out = {}
    for flag in (False, True):
        xpu.set_gpu(flag)
        _vv = _v.copy(); ts.preprocess_(_vv, PRE_SIGMA_PX)
        _c = ts.band_curves(_vv, _mask, PIX_BIN_M, BANDS[:2], TAUS[:12], 501, log=lambda *a: None)
        _P, _ = ts.invert_kernel_batch(np.array([_c['all']['g']]), PIPES['all'].kernel(D_UM)[:12], 1e-3)
        _out[flag] = (_vv, _c, _P)
    xpu.set_gpu(USE_GPU)
    log(f"GPU vs CPU: preprocess max|diff| {np.abs(_out[0][0] - _out[1][0]).max():.2e}, "
        f"band curves max|diff| {max(np.abs(_out[0][1][n]['g'] - _out[1][1][n]['g']).max() for n in _out[0][1]):.2e}, "
        f"CONTIN max|dp| {np.abs(_out[0][2] - _out[1][2]).max():.2e}   (float32 movie: ~1e-6 expected)")
    del _v, _vv, _out
""")

# ─────────────────────────────── part A ───────────────────────────────
md(r"""
## A. 侷限擴散 / 結合–解離 / fBm 經過同一條 D9 CONTIN 會不會變成我們的雙峰？
和 `subdiff_control_2026-12-08` 完全同一套：逐 pixel 高斯過程（scalar iPSF、5000 幀、'nor1'、W=1501 去漂移、
噪聲調到真實 ROI 的 0.00227、λ ∈ {1e‑4, 1e‑3, 1e‑2}）。每個替代模型先**擬合到兩群曲線**（＝最像資料的那一組參數，matched），
再加一組參數掃描。「像我們的雙峰」＝ 0.09–100 µm²/s 內三個 λ 都 2 峰、峰位穩定 ±0.3 dec、相距 10–60×、峰間空谷、快峰 ≥ 20%。
""")

code(r"""
# ── A: CONTIN shape control (per-pixel GP simulation, D9 pipeline) ──
import twostage_contin_control as tcc; importlib.reload(tcc)
t0 = time.time()
A_TAB, A_RES = tcc.run_all(OUT_DIR, seeds=A_SEEDS, scan_seeds=A_SCAN_SEEDS, procs=PROCS, quick=QUICK, log=log)
A_VERDICT = tcc.judge_partA(A_TAB)
log(f'\n{"condition":42s} {"like ours":>9s} {"2 peaks":>8s} {"slow":>7s} {"fast":>7s} {"fast share":>10s}')
for t in A_TAB:
    log(f"{t['name']:42s} {t['ours']:>4d}/{t['seeds']:<4d} {t['two_all']:>4d}/{t['seeds']:<3d} "
        f"{t['slow']:7.3g} {t['fast']:7.3g} {t['fast_share']:10.2f}")
for k, v in A_VERDICT.items():
    log(f'  {k:58s} {v}')
RESULT['A'] = dict(table=A_TAB, verdict=A_VERDICT)
save_results()

# figure: median P(D) at lambda = 1e-3 for the matched models + like-ours rate of every condition
import subdiff_contin_control as sc
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
for n in ['twopop (control)', 'fbm matched', 'confined matched', 'exchange matched']:
    ps = [np.array(r['hp']['runs'][1]['p']) for r in A_RES if r['name'] == n]
    if ps: ax[0].semilogx(sc.D_UM, np.median(ps, 0), label=n)
for v in REAL.values(): ax[0].axvline(v, color='k', ls=':', lw=0.8)
ax[0].set_xlabel('D [um^2/s]'); ax[0].set_ylabel('P(D), median over seeds (lambda=1e-3)')
ax[0].set_title('A: CONTIN on matched models (dotted = real peaks)'); ax[0].legend(fontsize=8)
names = [t['name'] for t in A_TAB]; rate = [t['ours'] / max(t['seeds'], 1) for t in A_TAB]
cols = ['k' if n.startswith('twopop') else 'C0' if n.startswith('fbm') else 'C1' if n.startswith('confined') else 'C2'
        for n in names]
ax[1].barh(range(len(names)), rate, color=cols); ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names, fontsize=7)
ax[1].invert_yaxis(); ax[1].set_xlabel('"looks like ours" rate'); ax[1].axvline(0.25, color='r', ls=':')
ax[1].set_title('A: signature rate (black = two pops, blue fBm, orange confined, green exchange)')
savefig('A_contin_control.png')
log(f'part A {time.time() - t0:.0f}s')
""")

# ─────────────────────────────── part B sims ───────────────────────────────
md(r"""
## B‑1. q 依賴性測試先在合成影片上校正
每個模型做一支合成影片（每個空間頻率模態是獨立高斯過程，ACF = S(q)F(q,t)；加 12% 白噪聲；
再走**和真實影片完全相同**的前處理 → 頻帶濾波 → 去漂移 → ROI 曲線 → 擬合）。
替代模型的參數取「整核 all‑q 曲線最像兩群」的那一組（最難分的情況）。
**B0 有效條件**：兩群影片不判 FAIL，而且每個替代模型影片都判 FAIL。
""")

code(r"""
# ── B-1: q test on synthetic movies of every model ──
t0 = time.time()
g_all = (1 - SIM_WHITE) * PIPES['all'].expected(TWOPOP)
SIM_MODELS = {'twopop': TWOPOP}
for k in ('fbm', 'confined', 'exchange'):
    f = ts.fit_model(k, [PIPES['all']], [g_all], [np.full(len(TAUS), 2.3e-3)])
    SIM_MODELS[k] = f['model']
    log(f'matched {k:9s}: {f["text"]}   (rms vs two-pop all-q curve = {f["rms_over_noise"][0]:.2f} x 0.0023)')
B_SIM = []
for k, m in SIM_MODELS.items():
    for seed in range(SIM_SEEDS):
        log(f'\n=== synthetic movie: {k} (seed {seed}, {SIM_N}x{SIM_N}x{N_FRAMES}) : {ts.describe(m)}')
        cv, info = ts.sim_band_case(m, SIM_N, N_FRAMES, DT, BANDS, TAUS, HP_W, Q2X, SX, OPT, seed=seed,
                                    white=SIM_WHITE, pre_sigma_px=PRE_SIGMA_PX, n_side=N_SIDE, log=log)
        r = ts.q_test(cv, [PIPES[n] for n in BNAMES], BNAMES, log=log, procs=PROCS)
        B_SIM.append(dict(model=k, seed=seed, truth=ts.describe(m), rows=r['rows'], qs=r['qs'], verdict=r['verdict'],
                          dBIC={kk: v['dBIC_vs_twopop'] for kk, v in r['cmp']['fits'].items()}, best=r['cmp']['best']))
        log(f'  ({time.time() - t0:.0f}s)')
        gc.collect()
ov = {k: [c['verdict']['OVERALL two populations'] for c in B_SIM if c['model'] == k] for k in SIM_MODELS}
B0 = 'PASS' if (all(v != 'FAIL' for v in ov['twopop']) and
                all(v == 'FAIL' for k in ov if k != 'twopop' for v in ov[k])) else 'FAIL'
log(f'\nB0 test validity on synthetic movies: {B0}   {ov}')
RESULT['B_sim'] = dict(cases=B_SIM, B0=B0, matched={k: ts.describe(m) for k, m in SIM_MODELS.items()})
save_results()

def plot_q(rows_by_label, title, fn):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for lab, rows in rows_by_label.items():
        q2 = np.array([r['q_eff'] ** 2 for r in rows])
        for j, (key, se) in enumerate((('Ds', 'se_log10Ds'), ('Df', 'se_log10Df'))):
            y = np.array([r[key] for r in rows]); e = np.array([r[se] for r in rows])
            ax[j].errorbar(q2, y, yerr=[y - y / 10 ** e, y * 10 ** e - y], marker='o', capsize=3, label=lab)
        ax[2].errorbar(q2, [r['f'] for r in rows], yerr=[r['se_f'] for r in rows], marker='o', capsize=3, label=lab)
    for j, t in enumerate(('slow D per band', 'fast D per band', 'fast fraction per band')):
        ax[j].set_xscale('log'); ax[j].set_xlabel('q_eff^2 [um^-2]'); ax[j].set_title(t)
        if j < 2: ax[j].set_yscale('log'); ax[j].set_ylabel('D [um^2/s]  (flat = Gamma ~ q^2)')
    ax[2].legend(fontsize=7); fig.suptitle(title); savefig(fn)

plot_q({f"{c['model']} s{c['seed']}": c['rows'] for c in B_SIM}, 'B-1 synthetic movies: two pops must be flat', 'B1_sim_q.png')
""")

# ─────────────────────────────── data ───────────────────────────────
md(r"""
## 讀真實影片（Zenodo COBRI）
和 one-shot 診斷相同：5000 幀、2×2 binning、除以時間中位數、再除以每幀 σ=4 px 高斯模糊；核 mask 來自 `data/condensation_mask.tif`。
""")

code(r"""
# ── data download (skip if the zip is already on Drive) ──
if os.path.exists(DRIVE_ZIP):
    ZIP_PATH = DRIVE_ZIP; log('zip on Drive:', ZIP_PATH)
else:
    if not os.path.exists(LOCAL_ZIP):
        subprocess.run(['wget', '-q', '--show-progress', '-O', LOCAL_ZIP, DATA_URL], check=True)
    ZIP_PATH = LOCAL_ZIP
    try:
        os.makedirs(os.path.dirname(DRIVE_ZIP), exist_ok=True); shutil.copy(LOCAL_ZIP, DRIVE_ZIP)
        log('copied to Drive for next time:', DRIVE_ZIP)
    except Exception as e:
        log('could not copy to Drive:', e)
with zipfile.ZipFile(ZIP_PATH) as z:
    infos = sorted(z.infolist(), key=lambda x: -x.file_size)
names = [os.path.basename(x.filename) for x in infos]
if VIDEO_FNAME not in names:
    tifs = [os.path.basename(x.filename) for x in infos if x.filename.lower().endswith(('.tif', '.tiff'))]
    log(f'{VIDEO_FNAME!r} not in zip -> largest tif {tifs[0]!r}'); VIDEO_FNAME = tifs[0]

def load_video(path, fname, n_frames, bin_factor, start_frame=0):
    def _find(root, name):
        for dp, _, fs in os.walk(root):
            if name in fs: return os.path.join(dp, name)
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    vp = _find(EXTRACT_DIR, fname)
    if not vp:
        with zipfile.ZipFile(path) as z:
            member = next(x for x in z.infolist() if os.path.basename(x.filename) == fname)
            z.extract(member, EXTRACT_DIR)
        vp = _find(EXTRACT_DIR, fname)
    H0, W0 = tifffile.imread(vp, key=0).shape
    Hb, Wb = H0 // bin_factor, W0 // bin_factor
    raw = np.empty((n_frames, Hb, Wb), np.float32)
    for s in range(0, n_frames, 100):
        e = min(s + 100, n_frames)
        ch = tifffile.imread(vp, key=range(start_frame + s, start_frame + e)).astype(np.float32)
        raw[s:e] = ch[:, :Hb * bin_factor, :Wb * bin_factor].reshape(e - s, Hb, bin_factor, Wb, bin_factor).mean((2, 4))
    log(f'[load] {fname}: frames [{start_frame},{start_frame + n_frames})  binned {raw.shape}')
    return raw

def load_mask(shape):
    mk = np.asarray(tifffile.imread(MASK_PATH)).squeeze()
    if mk.ndim == 3: mk = mk[..., 0]
    if mk.shape != shape: mk = zoom(mk, (shape[0] / mk.shape[0], shape[1] / mk.shape[1]), order=0)
    bd = np.zeros(shape, bool); bd[0, :] = bd[-1, :] = bd[:, 0] = bd[:, -1] = True
    return mk == min(np.unique(mk), key=lambda z: (mk[bd] == z).mean())

t0 = time.time()
VP = load_video(ZIP_PATH, VIDEO_FNAME, N_FRAMES, BIN_FACTOR, START_FRAME)
NUC = load_mask(VP.shape[1:])
ts.preprocess_(VP, PRE_SIGMA_PX)
NUC_IN = binary_erosion(NUC, iterations=ERODE_PX)
log(f'nucleus {int(NUC.sum())} px; eroded by {ERODE_PX} px for the bands: {int(NUC_IN.sum())} px  ({time.time() - t0:.0f}s)')
plt.figure(figsize=(5, 5)); plt.imshow(VP[:200].std(0), cmap='gray')
plt.contour(NUC, [0.5], colors='y'); plt.contour(NUC_IN, [0.5], colors='c'); plt.title('std(200 frames); yellow nucleus, cyan band ROI')
savefig('data_mask.png')
""")

# ─────────────────────────────── part B real ───────────────────────────────
md(r"""
## B‑2. 真實影片的 q 依賴性
每個頻帶：ROI 曲線（噪聲 = 空間 4×4 區塊 jackknife 與時間半段差，取大者）、iPSF‑kernel CONTIN、自由兩群擬合（每頻帶的 D_s、D_f、f），
再做 4 個頻帶的聯合擬合（共用物理參數）。判定 Q1–Q4 見最上面的表。
""")

code(r"""
# ── B-2: real movie, q bands ──
t0 = time.time()
CURV = ts.band_curves(VP, NUC_IN, PIX_BIN_M, BANDS, TAUS, HP_W, n_side=N_SIDE, log=log)
np.savez(os.path.join(OUT_DIR, 'band_curves.npz'), taus=np.array(TAUS),
         **{f'{n}_{k}': CURV[n][k] for n in CURV for k in ('g', 'sig', 'g1', 'g2', 'num', 'den')})
log(f'band curves {time.time() - t0:.0f}s')

# per-band CONTIN
B_CONTIN = {}
fig, axs = plt.subplots(1, len(BANDS), figsize=(4 * len(BANDS), 3.3), sharey=True)
for ax, (n, c, w) in zip(axs, BANDS):
    K = PIPES[n].kernel(D_UM)
    runs = ts.contin_band(CURV[n]['g'], K, D_UM, LAMBDAS)
    B_CONTIN[n] = [dict(lam=r['lam'], peaks=r['peaks'], mass=r['mass'], slow=r['slow'], fast=r['fast'],
                        white=r['white'], resid=r['resid']) for r in runs]
    for r in runs:
        ax.semilogx(D_UM, r['p'], label=f"lam {r['lam']:.0e}")
        log(f"  CONTIN {n:>6s} lam={r['lam']:.0e}: peaks {np.round(r['peaks'], 3)} mass {np.round(r['mass'], 2)} "
            f"white {r['white']:.2f} resid {r['resid']:.5f}")
    for v in REAL.values(): ax.axvline(v, color='k', ls=':', lw=0.8)
    ax.set_title(f"{n}  q_eff={math.sqrt(PIPES[n].q2_eff_um):.1f}/um"); ax.set_xlabel('D [um^2/s]')
axs[0].set_ylabel('P(D)'); axs[0].legend(fontsize=7)
savefig('B2_real_contin_bands.png')

B_REAL = ts.q_test(CURV, [PIPES[n] for n in BNAMES], BNAMES, log=log, procs=PROCS)
RESULT['B_real'] = dict(rows=B_REAL['rows'], qs=B_REAL['qs'], verdict=B_REAL['verdict'], contin=B_CONTIN,
                        fits={k: dict(text=v['text'], chi2=v['chi2'], dBIC=v['dBIC_vs_twopop'], theta=v['theta'],
                                      rms_over_noise=v['rms_over_noise'])
                              for k, v in B_REAL['cmp']['fits'].items()},
                        inflation=B_REAL['cmp']['inflation'],
                        noise={n: dict(sig_median=float(np.median(CURV[n]['sig'])), half=CURV[n]['half_noise'])
                               for n in CURV})
save_results()
plot_q({'real': B_REAL['rows']}, 'B-2 real movie (flat = two populations)', 'B2_real_q.png')

# curves + every joint model in every band
fig, axs = plt.subplots(1, len(BNAMES), figsize=(4.2 * len(BNAMES), 3.4), sharey=True)
for j, (ax, n) in enumerate(zip(axs, BNAMES)):
    ax.errorbar(TAUS, CURV[n]['g'], yerr=CURV[n]['sig'], fmt='ko', ms=3, capsize=2, label='data')
    for k, f in B_REAL['cmp']['fits'].items():
        ax.plot(TAUS, f['curves'][j], label=f"{k} (dBIC {f['dBIC_vs_twopop']:+.0f})")
    ax.set_xscale('log'); ax.set_title(n); ax.set_xlabel('tau [frames]')
axs[0].set_ylabel('G(tau)'); axs[0].legend(fontsize=7)
savefig('B2_real_joint_fits.png')
""")

# ─────────────────────────────── part C ───────────────────────────────
md(r"""
## C. 整核曲線的模型比較（D12 補完）
不做頻帶濾波、不侵蝕 mask（整個核），用 D9 的 `RECON_TAUS` 和延長的 `TAUS` 各做一次，五個模型一起比。
""")

code(r"""
# ── C: whole-nucleus model comparison (D12 + confined + exchange) ──
t0 = time.time()
CW = ts.band_curves(VP, NUC, PIX_BIN_M, [('all', None, None)], TAUS, HP_W, n_side=N_SIDE, log=log)['all']
idx = [TAUS.index(t) for t in RECON_TAUS]
pipe_r = ts.Pipe(RECON_TAUS, T_EFF, DT, BSPEC[0][1], BSPEC[0][2], hp_W=HP_W)
C_OUT = {}
for tag, pipe, g, sig in (('RECON_TAUS (D9 lags)', pipe_r, CW['g'][idx], CW['sig'][idx]),
                          ('TAUS (to 1024)', PIPES['all'], CW['g'], CW['sig'])):
    log(f'\n--- whole nucleus ({CW["n_px"]} px), {tag}: half-split noise {CW["half_noise"]:.5f} ---')
    cmp_ = ts.compare_models([pipe], [g], [sig], verbose=True, procs=PROCS)
    d = {k: v['dBIC_vs_twopop'] for k, v in cmp_['fits'].items() if k != 'twopop'}
    v = 'FAIL' if any(x < -10 for x in d.values()) else 'PASS' if all(x > 10 for x in d.values()) else 'INCONCLUSIVE'
    runs = ts.contin_band(g, pipe.kernel(D_UM), D_UM, LAMBDAS, win=(0.09, 100.0))
    sigC = ts.contin_signature([dict(peaks=r['peaks'], peak_mass=r['mass'], p=r['p'], resid=r['resid']) for r in runs], D_UM)
    for r in runs:
        log(f"  CONTIN lam={r['lam']:.0e}: peaks {np.round(r['peaks'], 3)} mass {np.round(r['mass'], 2)}")
    log(f'  CONTIN signature like the D9 result: {sigC["ours"]}  (slow {sigC["slow"]:.3g}, fast {sigC["fast"]:.3g})')
    log(f'  C verdict ({tag}): {v}')
    C_OUT[tag] = dict(verdict=v, inflation=cmp_['inflation'], signature=sigC,
                      fits={k: dict(text=f['text'], chi2=f['chi2'], dBIC=f['dBIC_vs_twopop'],
                                    rms_over_noise=f['rms_over_noise'][0], curve=f['curves'][0])
                            for k, f in cmp_['fits'].items()})
RESULT['C'] = C_OUT
save_results()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a_, (tag, o) in zip(ax, C_OUT.items()):
    tt = RECON_TAUS if tag.startswith('RECON') else TAUS
    gg = CW['g'][idx] if tag.startswith('RECON') else CW['g']; ss = CW['sig'][idx] if tag.startswith('RECON') else CW['sig']
    a_.errorbar(tt, gg, yerr=ss, fmt='ko', ms=3, capsize=2, label='data')
    for k, f in o['fits'].items(): a_.plot(tt, f['curve'], label=f"{k} dBIC {f['dBIC']:+.0f}")
    a_.set_xscale('log'); a_.set_title(f'C: whole nucleus, {tag}'); a_.set_xlabel('tau [frames]'); a_.legend(fontsize=7)
savefig('C_whole_nucleus.png')
log(f'part C {time.time() - t0:.0f}s')
""")

# ─────────────────────────────── summary ───────────────────────────────
md(r"""
## 總表
""")

code(r"""
# ── summary table (also written to OUT_DIR/summary.md) ──
from IPython.display import Markdown, display
qs = B_REAL['qs']; vB = B_REAL['verdict']
fits = RESULT['B_real']['fits']
rows = [('A0', 'positive control reproduces the two-peak signature',
         f"{next(t['ours'] for t in A_TAB if t['name'].startswith('twopop'))}/{A_SEEDS}",
         A_VERDICT['positive control (two pops) reproduces the signature'])]
for code_, fam in (('A1', 'fbm'), ('A2', 'confined'), ('A3', 'exchange')):
    tm = next(t for t in A_TAB if t['name'] == f'{fam} matched')
    sc_ = [t for t in A_TAB if t['scan'] and t['name'].startswith(fam)]
    mx = max([t['ours'] / max(t['seeds'], 1) for t in sc_] or [0])
    rows.append((code_, f'{fam}: cannot mimic the two-peak CONTIN signature',
                 f"matched {tm['ours']}/{tm['seeds']}, scan max {mx:.0%}", A_VERDICT[f'{fam}: cannot mimic the two-peak signature']))
rows.append(('B0', 'q test separates the models on synthetic movies',
             '; '.join(f"{k}: {'/'.join(v)}" for k, v in ov.items()), B0))
rows.append(('Q1', 'slow rate ~ q^2', f"nu_slow = {qs['nu_slow']:.2f} ± {qs['se_nu_slow']:.2f}", vB['Q1 slow rate ~ q^2']))
rows.append(('Q2', 'fast rate ~ q^2', f"nu_fast = {qs['nu_fast']:.2f} ± {qs['se_nu_fast']:.2f}", vB['Q2 fast rate ~ q^2']))
rows.append(('Q3', 'f_fast independent of q', f"{qs['f_slope_per_dec_q2']:+.3f} ± {qs['se_f_slope']:.3f} /dec q^2",
             vB['Q3 f_fast independent of q']))
rows.append(('Q4', 'joint 4-band fit: alternatives dBIC > +10',
             ', '.join(f"{k} {v['dBIC']:+.0f}" for k, v in fits.items() if k != 'twopop'), vB['Q4 joint multi-band fit']))
rows.append(('Q', 'OVERALL two populations (q test, real movie)', '', vB['OVERALL two populations']))
for tag, o in C_OUT.items():
    rows.append(('C', f'whole nucleus model comparison, {tag}',
                 ', '.join(f"{k} {v['dBIC']:+.0f}" for k, v in o['fits'].items() if k != 'twopop'), o['verdict']))
md_ = ['| | test | measured | result |', '|---|---|---|---|'] + [f'| {a} | {b} | {c} | **{d}** |' for a, b, c, d in rows]
md_ += ['', '**Real-movie per-band two-population fits**', '',
        '| band | q_eff [1/um] | D_slow [um^2/s] | D_fast [um^2/s] | f_fast | rms/noise |', '|---|---|---|---|---|---|']
md_ += [f"| {r['band']} | {r['q_eff']:.2f} | {r['Ds']:.3g} (±{r['se_log10Ds']:.2f} dec) | {r['Df']:.3g} (±{r['se_log10Df']:.2f} dec) "
        f"| {r['f']:.2f} ± {r['se_f']:.2f} | {r['rms_over_noise']:.2f} |" for r in B_REAL['rows']]
md_ += ['', '**Joint 4-band fits (real movie)**', '', '| model | dBIC vs two pops | rms/noise per band | parameters |', '|---|---|---|---|']
md_ += [f"| {k} | {v['dBIC']:+.1f} | {', '.join(f'{x:.2f}' for x in v['rms_over_noise'])} | {v['text']} |"
        for k, v in sorted(fits.items(), key=lambda kv: kv[1]['dBIC'])]
md_ += ['', f"noise inflation applied before dBIC: {RESULT['B_real']['inflation']:.2f} (B), "
        + ', '.join(f"{t}: {o['inflation']:.2f}" for t, o in C_OUT.items()) + ' (C)']
open(os.path.join(OUT_DIR, 'summary.md'), 'w').write('\n'.join(md_))
RESULT['summary'] = [dict(code=a, test=b, measured=c, result=d) for a, b, c, d in rows]
save_results()
display(Markdown('\n'.join(md_)))
log('\n'.join(md_))
""")

code(r"""
# ── zip OUT_DIR and download (results.json, summary.md, log.txt, figures, band_curves.npz) ──
zp = shutil.make_archive('/content/twostage_q_test_outputs' if IN_COLAB else OUT_DIR, 'zip', OUT_DIR)
log('zipped:', zp)
try:
    from google.colab import files; files.download(zp)
except Exception:
    pass
""")

nb = dict(cells=CELLS, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                     language_info=dict(name='python'), colab=dict(provenance=[])),
          nbformat=4, nbformat_minor=5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'iscors_twostage_q_test.ipynb')
json.dump(nb, open(out, 'w'), indent=1, ensure_ascii=False)
print('wrote', os.path.abspath(out), len(CELLS), 'cells')
