# genpolicy — flow matching 方策は本当に diffusion より強いのか？

`PLAN.md` の実装計画（§2）を**自己完結・GPU1枚・シミュ完結**で実装した統制比較ハーネス。
ロボット実機/Robomimic の重い依存を入れずに、PLAN が殴り合わせたい科学的主張
（NFE・多峰性・統計的有意性・ベンチ依存の順位入れ替え）を**実データで再現**できる。

> 設計原則（PLAN §2）：**観測エンコーダ・行動表現・タスク・評価・学習予算を共有し、
> 生成ヘッドだけ差し替える**。差が出るなら、それは「生成過程の差」であってチューニング工数の差ではない。

---

## 何を実装したか（PLAN との対応）

| PLAN の要素 | 実装 |
|---|---|
| 共通ハーネス（ヘッド差し替え） | `GenerativeHead` インターフェース（`src/genpolicy/heads/base.py`）+ 共有バックボーン `CondMLP`（`nets.py`） |
| Diffusion（DDPM/DDIMサンプラ、1モデルでNFE曲線） | `heads/diffusion.py`：cosine schedule の ε予測、DDPM/DDIM を同一重みで切替 |
| Flow matching / rectified flow | `heads/flow.py`：CFM損失 `‖v_θ-(x1-x0)‖²`、Euler/Heun ODE |
| 少ステップ蒸留（consistency FM） | `heads/consistency.py`：flow ODE 教師からの consistency 蒸留、NFE∈{1,2,4} |
| MSE回帰（平均の破綻） | `heads/regression.py`：決定論ベースライン |
| NFEスイープ（評価時のみ・学習不要） | `eval.py::sweep_policy`（DDPM↔DDIM・ODEステップ・蒸留固定） |
| 実測レイテンシ（NFE≠レイテンシ） | `eval.py::measure_latency`（batch=1, warmup+median） |
| rliable 統計 | `stats.py`：IQM / 層別ブートストラップCI / performance profile / probability of improvement |
| 勝負スライド4枚 | `viz.py` → パレート / プロファイル+CI / 順位入れ替え表 / 多峰性可視化（+ 集約IQM, navロールアウト） |

### タスク（“ベンチ”）
PLAN の Robomimic/PushT の代わりに、**現象を制御可能に再現する2系統**を用意：

- **closed-loop nav（`tasks/nav2d.py`）**：障害物を**左 or 右**に避ける二峰デモで behavior cloning。
  受容ホライズン（action chunk）で閉ループ実行 → 成功率・衝突・レイテンシを測る。
  変種 `detour`/`narrow`/`slalom`。閉ループ制御の話（PLAN Part 3）と順位入れ替え（Part 4）を担う。
- **conditional sampling（`tasks/distributional.py`）**：`obstacle`（二峰＋禁止デッドゾーン）/
  `gaussians`（点モード）/ `arc`（曲がった多様体）。開ループ単発予測なので **NFE/多峰性が鋭く出る**。
  `obstacle` は MSE が**証明的に成功率0**（平均＝デッドゾーン）になる “平均の破綻” の見せ場。

なぜ2系統か：**開ループ（単発予測）では NFE と多峰性が致命的に効くが、閉ループはフィードバックで
ある程度救済される**——この差そのものが PLAN Part 3 の主張であり、Part 4 の「どのベンチで測るかで
結論が変わる」を実体化する。

---

## セットアップ

### 推奨：pixi（`pixi.toml` で宣言的・再現可能）
```bash
curl -fsSL https://pixi.sh/install.sh | bash      # 初回のみ（~/.pixi、sudo不要）
pixi install                                       # default env（toyハーネス＋torch cu128）
pixi run gpu-check                                 # CUDA/GPU 確認
pixi run test                                      # 18 テスト
pixi run toy-light                                 # LTの図を再現（toyベンチ）

# 標準シミュレータ（PushT / robosuite Lift）を使う場合：
pixi run -e sim setup-robosuite                    # robosuite を --no-deps で導入（teleop依存を回避）
pixi run -e sim get-pusht-data                     # PushT デモ(31MB)取得
pixi run -e sim pusht                              # PushT 実機グリッド
pixi run -e sim get-lift-data                      # Lift デモ(21MB)取得
bash scripts/setup_lift14.sh && bash scripts/run_lift14.sh   # Lift は robosuite 1.4.1 固定env で
```
default env は完全に宣言的。`sim` feature が標準シミュ一式を足す（詳細・落とし穴は [SIMULATORS.md](SIMULATORS.md)）。

### 代替：uv（同じ依存を手動で）
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy matplotlib pandas tqdm pyyaml
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
```

確認済み環境：RTX 5080 (16GB, sm_120) / torch 2.11.0+cu128 / Python 3.12.10。
`requirements.lock.txt`（uv の凍結）と `pixi.lock`（pixi のロック）の両方を同梱。

## 実行

```bash
# 1) 軽い end-to-end 検証（数分）— 少しだけ学習したモデルで全パイプライン＆全図を生成
.venv/bin/python scripts/run_experiment.py --preset smoke

# 2) 本番の図（3シード・全6ベンチ、数十分）
.venv/bin/python scripts/run_experiment.py --preset light

# 3) フル（5シード）
.venv/bin/python scripts/run_experiment.py --preset full
```

出力：`results/results.csv`（全数値）, `results/summary.json`（要点）, `figures/*.png`（勝負スライド）。

学習予算は `--steps`、シードは `--seeds 0 1 2` で上書き可。**NFEスイープと DDPM↔DDIM は評価時のみ＝
追加学習不要**なので、学習runは `ヘッド × タスク × シード` だけ（PLAN §2.4 の通り）。

---

## 図（勝負スライド）

- `fig1_pareto_dist.png` / `fig1b_pareto_nav.png` — **成功率 vs NFE / vs 実測レイテンシ**のパレート。
  「flow優位は低NFE帯」「NFE≠レイテンシ」を1枚で。
- `fig2_perf_profile.png` — **performance profile + 95%CI**（matched-NFE）。差が統計的に実在するか。
- `fig3_rank_reversal.png` — **ベンチ×手法の順位ヒートマップ**。行ごとに勝者が変わる。
- `fig4_multimodality.png` — 固定観測での**行動分布**。MSEは平均（デッドゾーン）へ潰れ、
  1ステップflowはモードを落とす。
- `fig5_aggregate_ci.png` — 集約 **IQM + 層別ブートストラップCI**（rliable 定番図）。
- `fig6_nav_rollouts.png` — nav の閉ループ軌跡（左右ルート / 回帰の直進衝突）。

---

## 結果の読み（`light` preset：3シード × 6ベンチ × 2500ステップ）

> 数値は `results/summary.json` と `results/results.csv` より。**絶対値ではなく現象**を読む。

**① 平均の破綻（なぜ生成モデルが要るか）** — `obstacle` で MSE回帰の成功率 = **0.000**。
固定観測での行動分布（fig4）を見ると、回帰はデッドゾーン中心の1点へ潰れる（mode-cover=0.00 /
dead-zone=1.00）。diffusion/flow は両モードを復元し成功率 **~0.99**。
→ 生成モデル方策は「多様性」ではなく **有効性・安全性** の側から必要、を実データで示せた。

**② NFE依存：flow優位は低NFE帯（fig1左）** — open-loop dist 集約 IQM：

| NFE | 1 | 2 | 5 | 10 | 50 |
|---|---|---|---|---|---|
| flow (Euler) | 0.20 | 0.29 | **0.76** | 0.83 | 0.84 |
| diffusion (DDIM) | 0.00 | 0.00 | 0.65 | 0.81 | 0.84 |

低NFEで flow が先行、高NFEで合流。改善確率 **P(flow > diffusion)**：
@NFE2 = **0.69 [0.67, 0.74]**（CIが0.5を除外＝統計的に実在）、@NFE5 = **1.00**。
→「flowが強い」は**低NFE帯に限定された主張**、を CI 付きで言える。

**③ 1ステップ生成は蒸留で買える（fig4 右2枚）** — `flow-euler@1` はモードを落とす
（cover=0.50 / dead-zone=1.00）が、`consistency@1` は両モードを復元（cover=1.00 /
dead-zone=0.02、成功率 **0.84**）。集約では **consistency@NFE2 ≈ diffusion@NFE10**（ともに ~0.82）を
**5倍少ないNFE**で達成（fig5）。

**③′ ただし「1ステップ」は手法依存（蒸留 vs from-scratch）** — few-step を2系統で比較：
- **consistency（flow蒸留）**：NFE=1 から強い（toy 0.84 / PushT実機 0.83）。
- **MeanFlow（from-scratch・平均速度の恒等式）**：NFE=1 は弱い（toy **0.48** / PushT **0.39**）が、
  **NFE=2 で急上昇**（toy obstacle 0.95・arc 1.00 / PushT **0.92**＝flow級）。
→ **「1ステップ化が効く」結論は蒸留か from-scratch かに依存**（PLAN 2.5「1ステップ化の手法依存」を実証）。
なお MeanFlow は naive-MSE では不安定（学習を増やすと悪化）で、論文の**adaptive損失＋logit-normal時刻**で安定化が要る点も留保。

**④ ベンチ依存の順位入れ替え（fig3）** — NFE≈5 の勝者：
- `arc`（曲がった多様体）→ **flow** が1位（直線ODEを5ステップで追従）
- `obstacle/gaussians/detour/narrow/slalom` → **consistency** が1位
- diffusion は低NFE帯で全ベンチ3位

→ **どのベンチ・どのNFEで測るかで結論が変わる**。単一ベンチ・単一NFEの「flow > diffusion」は交絡。

**⑤ 閉ループは低NFEに寛容（fig1b）** — nav は受容ホライズンのフィードバックで低NFEでも成功率が高く、
open-loop dist ほど NFE が鋭く効かない。→ PLAN Part 3 の「閉ループが計算の前提を変える」を実体化。

**結論（Part 0 の問いへの回答）**：高速化レースは**本物だが条件付き**。
*低NFE/低レイテンシが要る制御では蒸留(1-step)が効き、中NFEなら flow、潤沢なNFEなら三者は実質同等*。
方法論的には **matched-NFE かつ CI付き** で報告しない限り「flowが強い」は言い過ぎになりうる。

---

## 標準シミュレータ（toyだけでなく実ベンチでも動く）

同じハーネスで **PushT** と **Robomimic Lift** を実機 sim で学習・評価できる（`heads/eval/stats/viz`
無改造、Task アダプタだけ追加）。手順・検証結果・落とし穴は **[SIMULATORS.md](SIMULATORS.md)**。

```bash
.venv/bin/python scripts/run_sim.py --bench pusht --backbone conv --steps 12000 --rollouts 30  # gym_pusht（MuJoCo不要）
bash scripts/setup_lift14.sh && bash scripts/run_lift14.sh   # robosuite 1.4.1（版固定env, MuJoCo）
```
- **PushT**（`tasks/pusht.py`）：時系列convバックボーン・**3シード**で **LTの主張を実ベンチ＋CI付きで再現**
  （主指標coverage）＝ **flowが低NFEでdiffusionを圧倒**（NFE1 coverage **0.86 vs 0.08**、diffusionはNFE≥5で追いつく）、
  consistencyが1ステップで高coverage＋最小レイテンシ、NFE≠レイテンシ、高NFEで三者~0.93（MLPは0.30止まり）。
  CSV `results/results_sim_pusht_conv_r30_s3.csv`、図 `figures/fig_sim_pusht_pareto.png`。
- **Robomimic Lift / Can / Square**（`tasks/robomimic.py`＝obsキー/次元/envを hdf5 から推定する一般アダプタ）：
  **robosuite 1.4.1 固定**（独立env `.venv-sim14`）でデモ版とobsを一致させ **BC成功**（忠実性 `max|diff|=0`、GT再生10/10）。
  **低NFEで flow≫diffusion は3タスク頑健**（diffusion NFE1 はすべて0.00、flow は Lift 0.96/Can 1.00/Square 0.68）。
  **難易度で順位入替**：易しい Lift/Can は十分NFEで~1.0、**最難 Square は diffusion がNFE50でも0.20**・生成系では flow 最良(0.88)・
  **単峰BCの regression が0.84で最強**（＝「生成方策が常勝ではない」PLAN留保を実証）。few-stepもタスク依存
  （consistency Lift 1.0→Square 0.20、MeanFlow Lift NFE1 0.96→Square 0.32）。当初の Lift success=0 は版不整合が原因で、
  env_args からの忠実再構成で解決済み。CSV `results/results_sim_{lift,can,square}.csv`。詳細は [SIMULATORS.md](SIMULATORS.md)。
- バックボーンは `--backbone {mlp,conv}` で切替（`nets.CondConv1D`＝Diffusion Policy風FiLM 1D-Conv）。詳細は [SIMULATORS.md](SIMULATORS.md)。
- **スライド資産**：`python scripts/make_matrix.py` → `figures/fig_matrix.png`（**全5ベンチ** toy/PushT/Lift/Can/Square ×methods×NFE のヒートマップ）。
  比較動画 `figures/{lift,can,square}_videos/`（`scripts/evaluate.sh <bench>` が SR grid と動画を一括生成）は **NFE=1で diffusion 0/6 vs flow/regression 6/6** を可視化。
  **評価は必ず SR＋動画の両方を出す**のがこのリポジトリの規約（[CLAUDE.md](CLAUDE.md)）。

## コードマップ

```
src/genpolicy/
  nets.py            共有バックボーン CondMLP（全ヘッド同容量）
  heads/             GenerativeHead と 4ヘッド（regression/diffusion/flow/consistency）
  tasks/             nav2d（閉ループ）/ distributional（条件付き生成）
                     pusht.py（gym_pusht 実機）/ robomimic_lift.py（robosuite/MuJoCo 実機）
  train.py           共有学習ループ + TrainedPolicy（正規化・EMA・サンプリング）
  eval.py            NFEスイープ・成功率・実測レイテンシ（nav/dist/sim を自動振り分け）
  stats.py           rliable流の頑健統計（自前実装＝依存ゼロ・透明）
  viz.py             勝負スライド4枚＋補助図
scripts/run_experiment.py   toy グリッド：学習→評価→統計→作図 を一気通貫
scripts/run_sim.py          標準シミュ（pusht/lift）の学習→実機NFEスイープ→Pareto
scripts/setup_lift14.sh     robosuite 1.4.1 固定env（.venv-sim14）構築 / run_lift14.sh で Lift 実行
SIMULATORS.md               標準シミュ導入・検証手順・落とし穴
```

## 留保（PLAN §2.5 の先回り＋自己批判レビューで確認した点）

本実装は**敵対的な自己レビュー**（数式・統計・公平性・タスクを6観点で独立監査→各指摘を懐疑者が検証）を
通している。確認された留保を正直に開示する：

- **チューニング工数の対称性**：from-scratch の全ヘッド（regression/diffusion/flow）で
  `steps/batch/optimizer/EMA/容量` を固定。ただし **consistency は flow 教師の蒸留段**なので
  総計算量は `flow_steps + distill_steps`（＝他より多い）。これは少ステップ蒸留の本質であり、
  “matched budget” で隠さず明示する。
- **安定化の対称性**：出力を `[-1.5,1.5]`（正規化空間）に**全ヘッド共通でクランプ**。
  diffusion は加えて標準的な x0-thresholding（DDPM/DDIM サンプラ固有）を内部で使う。
- **NFE≠レイテンシ**：両軸を別々に実測。Heun は `actual_nfe(nfe,"heun")` で真の評価回数を計上
  （評価グリッド {10,50} では Euler と同一評価回数）。横軸は「要求NFE（サンプラのステップ数）」と明記。
- **シミュ評価分散**：固定評価シード・複数シード・層別ブートストラップCI。**1シードではCIが
  ゼロ幅に潰れる**ため `n_runs<2` で警告（smoke=2/light=3/full=5 シード）。
- **EMA ウォームアップ**：短い run（smoke/light）では EMA 減衰が公称0.999に届かず**絶対スコアが
  やや低めに出る**（全ヘッド同条件なので順位比較は不変）。絶対値は full preset が最も信頼できる。
- **タスク実現可能性**：bimodal エキスパートはジッタ込みの開始点でも衝突しないことを保証
  （`narrow` の via_offset を是正済み）。`make_dataset` は衝突デモを除外＋警告するガード付き。
- **これは toy**：絶対値ではなく**現象**（NFE依存・多峰崩壊・順位入れ替え・統計の必要性）を示すもの。
  実Robomimic/PushT への拡張は同じ `GenerativeHead`/`sweep_policy` 接続で可能。

## テスト
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q   # 17 tests: 統計(rliable一致)・タスク・ヘッド
```
統計モジュールは実 `rliable` パッケージと **IQM/mean/median/probability-of-improvement が数値一致**することを検証済み。
