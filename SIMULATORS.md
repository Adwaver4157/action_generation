# SIMULATORS.md — 標準シミュレータでの学習・評価

このハーネスは **toy だけでなく標準ベンチでも動く**。`heads/ train.py eval.py stats.py viz.py`
は一切変えず、**Task アダプタ**（デモ読込＋env rollout）だけ差し替える設計。
本ドキュメントは、この環境（Python 3.12 / torch 2.11+cu128 / RTX 5080 / WSL2）で
**実際に検証した手順**を残す。

| ベンチ | sim | obs/act | 状態 | アダプタ |
|---|---|---|---|---|
| **PushT** | `gym_pusht`(pymunk) | state(5×2)→target(2×16) | ✅ 学習→実機rollout 動作確認 | `tasks/pusht.py` |
| **Robomimic Lift** | `robosuite`(MuJoCo) | lowdim(19×2)→OSC_POSE(7×16) | ✅ pipeline動作（envは忠実・BC把持は要追加学習） | `tasks/robomimic_lift.py` |

## pixi なら（推奨・宣言的）
```bash
pixi run -e sim setup-robosuite     # robosuite を --no-deps で導入（下記の落とし穴を自動回避）
pixi run -e sim get-pusht-data      # PushT デモ取得（31MB）
pixi run -e sim pusht               # PushT 実機グリッド
pixi run -e sim get-lift-data       # Lift デモ取得（21MB）
pixi run -e sim lift                # robosuite Lift 実機グリッド
```
`sim` feature は gym-pusht / pymunk(<7) / zarr(<2) / mujoco / cmake / mesalib を宣言的に入れる。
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

## ② Robomimic Lift（robosuite/MuJoCo。低次元obsなら描画不要）

```bash
# 1) robomimic 本体は egl-probe(=GLヘッダ+cmakeが要るビルド)を引くので入れない。
#    実機 rollout に必要な robosuite だけを --no-deps で入れ、teleop依存(pynput/evdev)を回避：
uv pip install --python .venv/bin/python --no-deps robosuite
uv pip install --python .venv/bin/python mujoco numba opencv-python-headless termcolor pillow h5py

# 2) デモ（21MB、Lift proficient-human low_dim）
curl -L -o data/lift_ph_low_dim.hdf5 \
  http://downloads.cs.stanford.edu/downloads/rt_benchmark/lift/ph/low_dim_v141.hdf5

# 3) 実行（headless は MUJOCO_GL=egl。run_sim.py が自動設定）
.venv/bin/python scripts/run_sim.py --bench lift --steps 3000 --rollouts 20
```
- デモは `robomimic` パッケージ無しで **h5py 直読み**（obs/action は版非依存の配列）。
- BC obs(19) = object(10)+eef_pos(3)+eef_quat(4)+gripper_qpos(2)、act(7)=OSC_POSE delta+gripper。
- rollout は robosuite 1.5.2 の `object-state/robot0_eef_*` から同じ19次元を再構成して実機実行、
  成功は `env._check_success()`。
- **検証済み**：robosuite 1.5.2 + mujoco 3.9.0 で Lift を headless 実行、学習→閉ループrollout が通る。

### 版整合：徹底診断の結論（dynamicsは忠実だが、忠実BCには版固定が必要）
段階的に切り分けた結果：
1. **dynamics は忠実**：`states[t]` に `set_state_from_flattened` で戻し記録 `actions` を再生 → **10/10成功**。
2. **obs→action は学習可能**：元の demo obs で回帰学習 → **train normalized-MSE ≈ 0.07**（obsは行動を強く説明、容易に過学習）。
3. **しかし rollout 成功率は 0**。原因は **観測関数と状態ベクトル配置が版間で変化**：
   - 同一 state index で cube 位置が `0.019` vs `0.026` とズレ ⇒ 32次元 state の qpos 配置が版で異なる。
   - 元obsで学習 → 1.5.2 env は**別のobsを返す** ⇒ 共変量シフト ⇒ 0成功。
   - `relabel_obs=True`（set_stateでobs再計算）→ 配置差でcubeが別位置に置かれobsがactionと不整合 ⇒ **学習すらできない**（train-MSE 0.85）。

⇒ **忠実な Lift BC には robosuite をデータセット版（~1.4.1）に固定**し、train-obs/eval-obs/state配置を一致させる必要がある。
（当初の「版固定は不要」は dynamics 限定では正しいが、**BCには不十分**だった。）固定が要るのは rollout env と
1.4.x のコントローラAPI（`load_controller_config(default_controller="OSC_POSE")`）だけ。既定は `relabel_obs=False`（元obsで学習）。

### 現状の到達点
- **パイプラインは完動**：`run_sim.py --bench lift` / `pixi run -e sim lift` が学習→実機NFEスイープ→CSV/図まで完走
  （本番グリッド18分、全ヘッド0成功＝上記の版整合が原因と特定済み）。
- **次の一手**：robosuite==1.4.1 を別env（py3.10系が無難）に固定し `_get_env` を1.4 APIに分岐 → train/eval の obs を
  一致させれば BC は解けるはず（obs→action は学習可能と確認済み）。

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
