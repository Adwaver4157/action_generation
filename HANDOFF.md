# HANDOFF — 引き継ぎメモ

最終更新：2026-06-15。`PLAN.md`（LT「flow matching方策は本当にdiffusionより強いのか」）の実装の進捗・既知課題・次の一手。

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
| 標準シミュ Lift（robosuite/MuJoCo）：パイプライン完動 | ⚠ **success=0（版整合・下記）** |
| PushT手法比較動画（同一シード10ep×4手法） | ✅ |
| 敵対的セルフレビュー→重大1＋計15件修正、テスト18本 | ✅ |
| pixi環境構築 | ✅ |

## 3. 主要結果（数値）
- **toy（light, 3seed×6bench）**：obstacleで回帰=0.000（平均の破綻）。P(flow>diffusion)@NFE2=0.69[0.67,0.74]（有意）/@NFE5=1.0。consistency@1=0.84。順位入れ替え（arc→flow / 他→consistency）。
- **few-step手法依存（NFE=1）**：consistency(蒸留)@1=0.84 vs **MeanFlow(from-scratch)@1=0.48**（toy）／0.83 vs 0.39（PushT）。MeanFlowはNFE=2で急上昇（PushT 0.92）。→「1ステップ化は手法依存」(PLAN2.5)を実証。MeanFlowはnaive-MSEで不安定→adaptive損失で安定化（`adaptive_p=0.5`）。
- **PushT（conv, 実機, 3seed・主指標coverage）**：**flowが低NFEでdiffusionを圧倒**（NFE1 coverage 0.86 vs 0.08、diffusionはNFE≥5で追いつく）、consistency 1ステップ0.83、高NFEで三者~0.93。CI付き。CSV `results/results_sim_pusht_conv_r30_s3.csv` / 図 `fig_sim_pusht_pareto.png`。手法比較動画でflow最安定（成功5/10）、regressionはep3/ep7でcov0.00の完全失敗。
  - ⚠ **注意（再発防止済み）**：以前 pixi検証スモークが `results_sim_pusht.csv` を上書きした不具合あり。`run_sim.py` は設定タグ付き出力＋「より完全な既存結果を上書きしない」ガードを追加済み。
- **Lift（conv, 実機, 1seed・本番グリッド18分）**：全ヘッド success=0.000（原因特定済み＝§4）。
- 図：`figures/`（fig1〜6、fig_sim_pusht_pareto、fig_sim_lift_pareto、pusht_videos/）。CSV：`results/`。

## 4. 既知の最重要課題：Lift が success=0 の根本原因（診断済み）
**robosuite版（インストール1.5.2 vs データセット~1.4.1）の不整合**が「観測関数」と「32次元state配置」に効いている：
1. **dynamics は忠実**：GT行動再生 10/10成功。
2. **obs→action は学習可能**：元demo obsで回帰 → train正規化MSE≈0.07（容易に過学習）。
3. **だが rollout=0**：1.5.2 envは学習時と**別のobsを返す**（同一state indexでcube位置 0.019 vs 0.026＝qpos配置が違う）→共変量シフト。
4. `relabel_obs=True`（set_stateでobs再計算）は逆効果：配置差でcubeが別位置→obsとactionが不整合→**学習不能**（MSE0.85）。既定は`relabel_obs=False`に修正済み。

→ **忠実なLift BCには robosuite==1.4.1 への版固定が必須**。`SIMULATORS.md`・`tasks/robomimic_lift.py` の docstring に反映済み。

## 5. 次にできること（優先度順）
1. **【Lift忠実化・本命】robosuite 1.4.1 を別env（py3.10系が無難）に固定** → `tasks/robomimic_lift.py::_get_env` を1.4 API（`from robosuite.controllers import load_controller_config; load_controller_config(default_controller="OSC_POSE")`）に分岐。train/eval obsが一致すればBCは解けるはず（obs→action学習可能を確認済み）。pixiに `feature.sim14` を足し別env化が綺麗。30〜60分・py3.12非互換リスクあり。
2. **【PushTのCI化】** `run_sim.py --bench pusht --seeds 0 1 2` で多シード → 層別ブートストラップCI付きPareto。`viz.fig_pareto`は既にCI対応。~40分。
3. ~~【MeanFlow追加】~~ ✅ **完了**：`heads/meanflow.py`（JVPで average velocity恒等式＋adaptive損失で安定化）。toy/PushT両方で「NFE=1は手法依存」を実証済み。残るとすれば MeanFlow の NFE=1 品質改善（時刻分布・p_flow_ratio チューニング）。
4. **【スライド化】** PLAN Part0-5に図を貼る（fig1〜6＋PushT実機＋動画）。
5. （任意）2D vs 3D観測軸、サンプル効率（デモ数）軸の拡張。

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
  render_one_method.py / compose_comparison.py  手法比較動画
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
pixi run -e sim get-lift-data  && pixi run -e sim lift
# 手法比較動画：
for h in regression diffusion flow consistency; do
  SDL_VIDEODRIVER=dummy .venv/bin/python scripts/render_one_method.py --head $h --episodes 10 --steps 8000; done
PYTHONPATH=src python scripts/compose_comparison.py
```
