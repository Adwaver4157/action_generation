# SIMULATORS.md — 標準シミュレータでの学習・評価

このハーネスは **toy だけでなく標準ベンチでも動く**。`heads/ train.py eval.py stats.py viz.py`
は一切変えず、**Task アダプタ**（デモ読込＋env rollout）だけ差し替える設計。
本ドキュメントは、この環境（Python 3.12 / torch 2.11+cu128 / RTX 5080 / WSL2）で
**実際に検証した手順**を残す。

| ベンチ | sim | obs/act | 状態 | アダプタ |
|---|---|---|---|---|
| **PushT** | `gym_pusht`(pymunk) | state(5×2)→target(2×16) | ✅ 学習→実機rollout 動作確認 | `tasks/pusht.py` |
| **Robomimic Lift** | `robosuite 1.4.1`(MuJoCo) | lowdim(19×2)→OSC_POSE(7×16) | ✅ **BC成功**（版固定`.venv-sim14`でobs一致→reg/flow/consistency=1.0） | `tasks/robomimic_lift.py` |

## pixi なら（推奨・宣言的）
```bash
pixi run -e sim setup-robosuite     # robosuite を --no-deps で導入（下記の落とし穴を自動回避）
pixi run -e sim get-pusht-data      # PushT デモ取得（31MB）
pixi run -e sim pusht               # PushT 実機グリッド
pixi run -e sim get-lift-data       # Lift デモ取得（21MB）
# Lift は版固定が要るので pixi(1.5.x) ではなく専用envで（§②）：
bash scripts/setup_lift14.sh && bash scripts/run_lift14.sh
```
`sim` feature は gym-pusht / pymunk(<7) / zarr(<2) / mujoco / cmake / mesalib を宣言的に入れる。
Lift だけは robosuite 1.4.1（=データセット版）固定が必要で、pixiのpython3.12と非互換のため独立venv `.venv-sim14`（§②）。
robosuite だけは teleop依存(pynput/evdev)のビルドを避けるため `setup-robosuite` タスク（`pip install --no-deps`）で導入。
以下は手動（uv 等）での同等手順。

---

## 共通の設計：Task インターフェース（接続点）
新しい sim を足すには、以下を満たす Task クラスを 1 つ書くだけ：
```python
class MySimTask:
    family = "sim"          # eval.py が closed-loop rollout 経路に振り分ける
    name   = "mysim"
    dim_obs, dim_act        # 観測履歴×状態次元 / 予測ホライズン×行動次元
    def make_dataset(n, seed) -> (obs[N,dim_obs], act[N,dim_act])  # デモ→(obs, action-chunk)
    def rollout(policy, seed) -> {"success": bool, "coverage": float}  # 実機を閉ループ実行
```
`eval.sweep_policy` が `family=="sim"` を検出して `sim_success`（逐次rollout）でNFEスイープする。
`heads / train / stats / viz` は無改造で再利用される。

---

## ① PushT（最優先・最も簡単。MuJoCo不要）

```bash
# 1) 環境（pymunk は 6.x 必須：7.x は add_collision_handler 廃止。zarr は 2.x でDPの古いstoreを読む）
uv pip install --python .venv/bin/python gym-pusht
uv pip install --python .venv/bin/python "pymunk>=6.2,<7" "zarr<3"

# 2) デモ（31MB、Diffusion Policy 公式 zarr）
mkdir -p data
curl -L -o data/pusht.zip https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
python -c "import zipfile; zipfile.ZipFile('data/pusht.zip').extractall('data/')"

# 3) 実行（headless は SDL_VIDEODRIVER=dummy。run_sim.py が自動設定）
#    --backbone conv = 時系列1D-Conv（Diffusion Policy風）。sim では既定で推奨。
.venv/bin/python scripts/run_sim.py --bench pusht --backbone conv --steps 12000 --rollouts 30
```
- obs=state(5)=[agent_xy, block_xy, block_angle]、act=target位置(2)∈[0,512]、`info['is_success']`/`coverage`。
- 観測履歴2フレーム・予測16・実行8の受容ホライズン（Diffusion Policy 標準）。

**検証済み実測（conv・12000step・各30 rollout・3シード、IQM）**：主指標は **coverage**
（PushTの厳密 is_success≥0.95 は疎なので coverage で勝負を見る）。CSV: `results/results_sim_pusht_conv_r30_s3.csv`、図: `figures/fig_sim_pusht_pareto.png`。

| 手法＼NFE（coverage IQM） | 1 | 2 | 5 | 10 | 50 |
|---|---|---|---|---|---|
| flow (Euler) | **0.856** | 0.850 | 0.915 | 0.928 | 0.933 |
| diffusion (DDIM) | **0.078** | 0.070 | 0.887 | 0.902 | 0.927 |
| consistency (1-step蒸留) | 0.826 | 0.813 | (nfe4:0.841) | – | – |
| **MeanFlow (from-scratch)** | **0.393** | **0.915** | (nfe4:0.906) | – | – |
| regression (MSE) | 0.773 | – | – | – | – |

（参考・厳密成功率 is_success の各手法ベスト：flow 0.57 / diffusion 0.47 / regression 0.43 / consistency 0.30 / MeanFlow 0.30。）

→ **実ベンチでも LT の主張が CI付きで再現**：(a) flow が**低NFE帯で diffusion を圧倒**
（NFE=1で coverage 0.86 vs **0.08**、diffusion は NFE≥5 で追いつく）、(b) **consistency が1ステップで高coverage＋最小レイテンシ**、
(c) **NFE≠レイテンシ**（右パネル）。高NFEでは三者が ~0.93 に接近。3シード層別ブートCIを帯で表示。
- **few-stepは手法依存（蒸留 vs from-scratch）**：**MeanFlow は NFE=1 が弱い（0.39）が NFE=2 で 0.92（flow級）に急上昇**。
  蒸留 consistency は NFE=1 から 0.83。→「1ステップ化が効くか」は蒸留か from-scratch かに依存（PLAN 2.5「1ステップ化の手法依存」）。
  MeanFlow は naive-MSE で不安定→adaptive損失＋logit-normal時刻で安定化（`heads/meanflow.py`, `adaptive_p=0.5`）。
- MLPバックボーン（`--backbone mlp`）だと coverage≈0.30 止まり → **時系列convで 0.93 まで改善**。
  さらに伸ばすなら DiffusionPolicy の Conditional UNet1D / Transformer に差し替え（`nets.CondConv1D` を参考に）。

## ② Robomimic Lift（robosuite **1.4.1** 固定。低次元obsなら描画不要）

デモ（`*_v141.hdf5`）は **robosuite 1.4.1** で収集されている。主env（pixi）の robosuite 1.5.x
では観測関数と32次元state配置が変わり、train-obsとeval-obsがズレて **BCが0成功**になる（下記の診断）。
そこで **データセット版に固定した別env `.venv-sim14`（py3.10）** を立て、rollout env を
**hdf5 の `env_args`（完全なOSC_POSE設定）からそのまま再構成**することで obs を一致させた。

```bash
# 1) 版固定env（uv, py3.10）を構築：robosuite==1.4.1 + mujoco 2.3.7 + numpy<2 + torch cu128
#    （pixiのdefault featureが python=3.12 を固定しており 1.4.1 と非互換のため独立venv）
bash scripts/setup_lift14.sh

# 2) デモ（21MB、Lift proficient-human low_dim, v141）
pixi run -e sim get-lift-data       # = curl .../lift/ph/low_dim_v141.hdf5

# 3) 実行（本番グリッド）。MUJOCO_GL=egl は run_lift14.sh が設定。
bash scripts/run_lift14.sh                                   # 4ヘッド・8000step・25rollout
bash scripts/run_lift14.sh --steps 3000 --rollouts 15 --heads regression   # 軽量確認
```
- デモは `robomimic` パッケージ無しで **h5py 直読み**（obs/action/states/`env_args` を直接取得）。
- BC obs(19) = object(10)+eef_pos(3)+eef_quat(4)+gripper_qpos(2)、act(7)=OSC_POSE delta+gripper。
- `_get_env` は **robosuite版で分岐**：<1.5 は env_args から忠実再構成（この経路）、1.5.x は composite-controller
  へフォールバック（obsがズレるためBCはoff-distribution）。

### 版整合：診断 → 修正（obsが完全一致しBCが解けた）
段階的に切り分け、最後に版固定で解決：
1. **dynamics は忠実**（版非依存）：`states[t]` を `set_state_from_flattened` で戻し記録 `actions` を再生 → **10/10成功**。
2. **obs→action は学習可能**：元の demo obs で回帰 → train normalized-MSE ≈ 0.07。
3. **1.5.x では rollout 成功率0**：観測関数＋32次元state配置が版で変化（同一indexで cube 位置 `0.019` vs `0.026`）
   → 学習時と**別のobs**を返す共変量シフト。`relabel_obs=True` も配置差で逆効果（train-MSE 0.85）。
4. **robosuite 1.4.1 に固定して解決**：env_argsから再構成した env で states→obs を再計算すると、
   保存obsと **max|diff| = 0.000000（全19次元完全一致）**／GT再生 10/10。train-obs == eval-obs となり共変量シフトが消える。

### 検証済み実測（conv・8000step・25 rollout・1シード、robosuite 1.4.1）
主指標 success（Liftは把持成功の二値）。CSV: `results/results_sim_lift.csv`、図: `figures/fig_sim_lift_pareto.png`。

| 手法＼NFE（success） | 1 | 2 | 4 | 5 | 10 | 50 |
|---|---|---|---|---|---|---|
| flow (Euler) | **0.96** | 1.00 | – | 1.00 | 1.00 | 0.96 |
| diffusion (DDIM) | **0.04** | 0.00 | – | 0.92 | 0.96 | 0.96 |
| consistency (1-step蒸留) | **1.00** | 1.00 | 1.00 | – | – | – |
| regression (MSE) | **1.00** | – | – | – | – | – |

→ **2つ目の標準ベンチでも LT の主張を再現**：(a) **flow が低NFEで diffusion を圧倒**（NFE=1 で 0.96 vs **0.04**、
diffusion は NFE≥5 で 0.92 に追いつく）、(b) **consistency が1ステップで 1.0＋最小レイテンシ**、(c) 高NFEで三者 ~0.96-1.0 に収束。
Liftは単峰・proficient-human デモなので **regression も 1.0**（多峰崩壊が起きるPushT/toyとは対照的＝タスク依存）。
- 計算コスト：本番グリッド ≈ 36分／シード（学習4ヘッド≈8分＋逐次rollout）。CI化は多シードが必要（任意の次の一手）。

---

## WSL2 / ヘッドレス描画の注意
- PushT: `SDL_VIDEODRIVER=dummy`（pygame）。`tasks/pusht.py` が `setdefault` 済み。
- robosuite/MuJoCo: `MUJOCO_GL=egl`（`libEGL.so.1` はこの環境に存在）。低次元obsならGL契機なしで物理のみ＝不要なことも多い。
- **画像obs の robomimic** をやる場合のみ、`egl-probe` のビルドにシステムGL開発パッケージが要る：
  ```bash
  sudo apt-get install -y cmake libegl1-mesa-dev libgl1-mesa-dev libosmesa6-dev
  uv pip install robomimic        # これで egl-probe がビルドできる
  ```

## 計算コストの目安（RTX 5080）
- 学習：sim でも MLP は軽い（数千step ≈ 数十秒/ヘッド）。
- 評価：**実機 rollout は逐次**（PushT ≈ 0.4s/ep、Lift ≈ 1.5s/ep）。
  フルNFEスイープ×多ロールアウト×多シードは数十分〜。まず `--rollouts` を小さく、効く軸だけ広げる。

## 既知の落とし穴（この環境で踏んだもの）
1. `gym-pusht` + pymunk 7.x → `add_collision_handler` 無し。→ `pymunk<7` に固定。
2. `robomimic` → `egl-probe` が cmake/GLヘッダ要求で失敗。→ robosuite を `--no-deps`、画像obs時のみ apt 導入。
3. `robosuite` 既定依存 `pynput`→`evdev` がカーネル入力ヘッダ要求で失敗。→ `--no-deps`＋必要分のみ手動。
4. データセット版と robosuite 版の不整合 → 忠実成功率は版固定が必要。
