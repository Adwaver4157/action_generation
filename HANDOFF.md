# HANDOFF — 引き継ぎメモ

最終更新：2026-06-16。`PLAN.md`（LT「flow matching方策は本当にdiffusionより強いのか」）の実装の進捗・既知課題・次の一手。

---

## 0. これは何か
生成系**行動方策**（regression / diffusion / rectified-flow / consistency蒸留）を**観測・行動・タスク・評価・学習予算を共有し、生成ヘッドだけ差し替え**て統制比較するハーネス。toyベンチ＋標準シミュ（PushT / Robomimic Lift）の両方で、LTの主張（NFE依存・多峰崩壊・統計の必要性・ベンチ依存の順位入れ替え）を実データで示す。

## 1. 環境構築
- **pixi（推奨・宣言的）**：`pixi.toml` + `pixi.lock`。
  - `pixi install` → default env（toy＋torch cu128、検証済：gpu-check=cuda True / test=18 pass）
  - `pixi run test` / `pixi run toy-light` / `pixi run gpu-check`
  - 標準シミュ：`pixi run -e sim setup-robosuite`（robosuiteを--no-depsで導入）→ `pixi run -e sim get-pusht-data` / `pusht` / `get-lift-data` / `lift`
- **uv（代替）**：`.venv` + `requirements.lock.txt`（torch 2.11.0+cu128 / Python3.12.10 / RTX5080 sm_120）。
- データ（`data/`、計91MB）はgit除外。`pixi run -e sim get-*-data` で再取得可。

## 2. 現状サマリ（done / 状態）
| 項目 | 状態 |
|---|---|
| 共有ハーネス（`GenerativeHead`＋`CondMLP`/`CondConv1D`） | ✅ |
| 5ヘッド（regression/diffusion[DDPM,DDIM]/flow[Euler,Heun]/consistency蒸留/**MeanFlow from-scratch**） | ✅ |
| タスク：nav2d（閉ループ）/ distributional（obstacle,gaussians,arc） | ✅ |
| rliable統計を自前実装（実rliableと数値一致を検証） | ✅ |
| toyグリッド（run_experiment.py, smoke/light/full）＋勝負スライド4枚＋補助図 | ✅ |
| 時系列convバックボーン（`--backbone conv`、Diffusion Policy風FiLM 1D-Conv） | ✅ |
| 標準シミュ PushT（gym_pusht）：実機で学習→NFEスイープ→Pareto | ✅ **LT主張を実機で再現** |
| 標準シミュ Robomimic（**1.4.1**固定の一般アダプタ `tasks/robomimic.py`）：**Lift / Can / Square** | ✅ **BC成功・3タスクでLT主張＋順位入替を再現**（§3,§4） |
| 手法比較動画：PushT（同一シード10ep×4手法）＋ **Lift（NFE=1、diff 0/6 vs 他 6/6）** | ✅ |
| MeanFlow NFE=1 チューニング（`tune_meanflow.py`）：トレードオフ特性化＋knob化 | ✅ |
| 敵対的セルフレビュー→重大1＋計15件修正、テスト20本 | ✅ |
| pixi環境構築 ＋ robosuite 1.4.1 別env（`.venv-sim14`/`setup_lift14.sh`） | ✅ |

## 3. 主要結果（数値）
- **toy（light, 3seed×6bench）**：obstacleで回帰=0.000（平均の破綻）。P(flow>diffusion)@NFE2=0.69[0.67,0.74]（有意）/@NFE5=1.0。consistency@1=0.84。順位入れ替え（arc→flow / 他→consistency）。
- **few-step手法依存（NFE=1）**：consistency(蒸留)@1=0.84 vs **MeanFlow(from-scratch)@1=0.48**（toy）／0.83 vs 0.39（PushT）。MeanFlowはNFE=2で急上昇（PushT 0.92）。→「1ステップ化は手法依存」(PLAN2.5)を実証。MeanFlowはnaive-MSEで不安定→adaptive損失で安定化（`adaptive_p=0.5`）。
- **PushT（conv, 実機, 3seed・主指標coverage）**：**flowが低NFEでdiffusionを圧倒**（NFE1 coverage 0.86 vs 0.08、diffusionはNFE≥5で追いつく）、consistency 1ステップ0.83、高NFEで三者~0.93。CI付き。CSV `results/results_sim_pusht_conv_r30_s3.csv` / 図 `fig_sim_pusht_pareto.png`。手法比較動画でflow最安定（成功5/10）、regressionはep3/ep7でcov0.00の完全失敗。
  - ⚠ **注意（再発防止済み）**：以前 pixi検証スモークが `results_sim_pusht.csv` を上書きした不具合あり。`run_sim.py` は設定タグ付き出力＋「より完全な既存結果を上書きしない」ガードを追加済み。
- **Robomimic Lift/Can/Square（conv, 実機, robosuite 1.4.1固定, 1seed, 5ヘッド）**：**低NFEで flow≫diffusion は3タスク頑健**（diffusion NFE=1 はすべて0.00、flow は Lift 0.96/Can 1.00/Square 0.68）。**難易度で像が変わる＝順位入替**：易しい Lift/Can は十分NFEで~1.0だが、**最難 Square は diffusion が NFE=50でも0.20**・**生成系では flow 最良(0.88)**・**単峰BCの regression が 0.84 で最強**（「生成方策が常勝ではない」PLAN留保）。few-stepもタスク依存：consistency は Lift 1.0→Square 0.20、MeanFlow は Lift NFE=1 0.96→Square 0.32(NFE=2で0.76)。CSV `results/results_sim_{lift,can,square}.csv`。
- **MeanFlow NFE=1 のタスク依存（`tune_meanflow.py` の知見）**：時刻分布が NFE=1 のトレードオフを支配。logit-normal(既定)=単峰でよく較正（NFE=1 std≈σ）だが多峰NFE=1弱、uniform(`time_logit_std=0`)=多峰NFE=1を約2倍に改善（toy mean 0.21→0.46, arc 0.10→0.96）だが単峰で分散過大。→既定はlogit-normal維持＋uniformをknob化。**Liftで MeanFlow NFE=1=0.96** はこの「単峰較正良」と整合。
- 図：`figures/`（fig1〜6、fig_sim_{pusht,lift,can,square}_pareto、**fig_matrix**＝**全5bench**×methods×NFEヒートマップ、{pusht,lift,**can,square**}_videos/）。CSV：`results/`。
- **評価ルール（恒久）**：sim評価は**必ず SR＋動画の両方**を出す＝`scripts/evaluate.sh <bench>`（grid→`render_comparison.sh`）。動画(NFE=1)はLTの低NFE像を可視化：Can/Square とも **diffusion 0/6 vs flow/reg 6/6**、Square consistency 0/6（難タスクで蒸留無力）。CLAUDE.md Conventions 先頭に明記。
- **スライド資産**：`python scripts/make_matrix.py`（CSVだけから再生成）／Lift比較動画は `render_one_method_lift.py`×4並列→`compose_comparison.py --render-dir data/render_lift --out figures/lift_videos`。**NFE=1で diffusion 0/6 vs flow/consistency/regression 6/6** を可視化。

## 4. 【解決済み】Lift が success=0 だった件（版整合の根本原因→修正）
**robosuite版の不整合**（主env 1.5.2 vs データセット 1.4.1）が「観測関数」と「32次元state配置」に効き、
train-obsとeval-obsがズレて共変量シフト→0成功だった。診断：
1. **dynamics は忠実**（版非依存）：GT行動再生 10/10成功。
2. **obs→action は学習可能**：元demo obsで回帰 → train正規化MSE≈0.07。
3. **だが1.5.2では rollout=0**：1.5.2 envは学習時と**別のobs**（同一state indexでcube位置 0.019 vs 0.026＝qpos配置が違う）。
4. `relabel_obs=True` も配置差で逆効果（MSE0.85）。

**修正**：robosuite==1.4.1 を独立venv `.venv-sim14`（py3.10）に固定し、rollout env を **hdf5 `env_args`** から
忠実再構成（`_get_env` を版で分岐）。結果、states→obs 再計算が保存obsと **max|diff|=0.0（全19次元一致）**／GT再生10/10、
**BCが解けた**（§3の数値）。再現：`bash scripts/setup_lift14.sh && bash scripts/run_lift14.sh`。
`SIMULATORS.md §②`・`tasks/robomimic_lift.py` docstring に反映済み。

## 5. 次にできること（優先度順）
- ~~Lift忠実化~~ ✅（§4）／~~他robomimicタスク(Can/Square)~~ ✅／~~MeanFlow追加(3タスク)~~ ✅／~~MeanFlow NFE=1チューニング~~ ✅。
1. **【スライド化・最有力】** PLAN Part0-5に図を貼る：fig1〜6＋PushT Pareto＋**fig_matrix（全5bench）**＋Lift/PushT比較動画。
   成果は出揃った：toy（多峰崩壊）／PushT／Lift／Can／Square の**5層**で flow≫diffusion@低NFE＋難易度による順位入替を実証。
2. **【多シードCI】** robomimic 3タスクは1シード。`run_sim.py --bench X --seeds 0 1 2`（.venv-sim14）で層別ブートCI。~各1.5hr。
3. **【さらに横展開】**（任意）Transport（二腕＝robot1_*対応が要る）/ ToolHang、mh(multi-human)デモ、Lift/Can の比較動画。
4. （任意）2D-vs-3D観測軸・サンプル効率（デモ数）軸／uniform-time MeanFlow を多峰sim(PushT)で検証。

## 6. ファイルマップ
```
src/genpolicy/
  nets.py            CondMLP / CondConv1D（時系列conv）/ make_backbone
  heads/             base, regression, diffusion, flow, consistency（+__init__: build_head）
  tasks/             nav2d, distributional, pusht, robomimic_lift
  train.py eval.py stats.py viz.py utils.py
scripts/
  run_experiment.py  toyグリッド（smoke/light/full）
  run_sim.py         標準シミュ（pusht/lift, --backbone, --seeds）
  setup_lift14.sh    robosuite 1.4.1 固定env（.venv-sim14, py3.10）を構築
  run_lift14.sh      その env で Lift グリッドを実行（忠実BC）
  make_matrix.py     3bench×methods×NFE のヒートマップ figures/fig_matrix.png（CSVのみ）
  render_one_method.py / render_one_method_lift.py / compose_comparison.py  手法比較動画
  render_pusht.py    単一手法のGIF
tests/test_harness.py   18本（rliable一致・タスク・heads・conv・回帰テスト）
PLAN.md README.md SIMULATORS.md pixi.toml pixi.lock requirements.lock.txt
figures/ results/   成果物（dataはgit除外）
```

## 7. よくある操作
```bash
pixi run test                                   # テスト
pixi run toy-light                              # LTの図を再現
pixi run -e sim setup-robosuite                 # 初回のみ
pixi run -e sim get-pusht-data && pixi run -e sim pusht
# Lift は版固定env（robosuite 1.4.1）で（pixiの1.5.xはobjズレでBC不成立）：
pixi run -e sim get-lift-data
bash scripts/setup_lift14.sh && bash scripts/run_lift14.sh
# 手法比較動画：
for h in regression diffusion flow consistency; do
  SDL_VIDEODRIVER=dummy .venv/bin/python scripts/render_one_method.py --head $h --episodes 10 --steps 8000; done
PYTHONPATH=src python scripts/compose_comparison.py
```
