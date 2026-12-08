# 入力データ・テンソル仕様（SCHEMAS）

このドキュメントでは、`keiba-causal-ml` の各モジュールが受け取る DataFrame カラムと PyTorch テンソル形状の仕様をまとめています。実データ（JRA-VAN Data Lab. など）を接続する際のインターフェース定義として使ってください。

---

## 0. 時刻制約と時点オッズの定義

意思決定の基準時刻は **発走10分前・5分前・3分前**（`cutoff_ts = post_ts - 10分 / 5分 / 3分`）の3条件で統一的に比較しています。JRA 即PAT の投票締切（発走1分前）までいずれも自動処理の余裕があります。なお、JRA-VAN の時系列オッズは5分刻みで配信されるため、5分前と3分前は全レースの 99.89% で同じスナップショットを参照します。

| 条件名 | 参照できるオッズの条件 | 発走時刻からの目安 |
|---|---|---|
| **発走10分前オッズ** | `quoted_at <= post_ts - 10分` | 発走10分前時点の最新オッズ |
| **発走5分前オッズ** | `quoted_at <= post_ts - 5分` | 発走5分前時点の最新オッズ |
| **発走3分前オッズ** | `quoted_at <= post_ts - 3分` | 発走3分前時点の最新オッズ |

---

## 1. Stage A：騎手補正エンジン（`RetrospectiveJockeyAttributionEngine`）

対象：`src/keiba_causal_ml/stage_a/jockey_attribution.py`

### 入力 DataFrame カラム

| カラム名 | 型 | 必須 | 説明 |
|---|---|:---:|---|
| `race_id` | `str` | ○ | 16桁レースID（末尾2桁がレース番号 `01`〜`12`） |
| `race_date` | `datetime64` | ○ | 開催日（日次境界の判定に使用） |
| `cutoff_ts` | `datetime64` | ○ | 発走10分前の意思決定時刻（この時刻より前に解禁された過去結果のみ参照） |
| `horse_id` | `str` | ○ | 馬ID（乗り替わり前の前回騎手を追跡） |
| `jockey_id` | `str` | ○ | 当該レースで実際に騎乗する騎手ID（発走前に確定） |
| `finish_pos` | `float` / `int` | △ | 確定着順（`1`=1着、推論専用行では欠損可）。成績スコアは `[-1.0, +1.0]` にクリップ |
| `field_size` | `int` | △ | 出走頭数（省略時はレース内行数を使用、下限 `2`） |
| `speed_residual` | `float` | △ | レース基準で正規化したスピード指数残差（省略時は `0.0`） |
| `horse_rating_prior` | `float` | △ | 発走前時点の馬能力事前値。標準化 z スコア（`~N(0, 1)`、平均0・標準偏差1）を想定（省略時は `0.0`） |
| `result_available_at` | `datetime64` | △ | 結果確定時刻（省略時は翌日 `00:00`）。解禁時刻は `max(cutoff_ts + purge, result_available_at + purge, 翌日00:00)` |

### 出力特徴量（`CORE_JOCKEY_FEATURE_COLS`、すべてレース内 z スコア化・`[-4, +4]` クリップ）

`jk_mu_z`, `jk_top3_eb_z`, `jk_ewm30_top3_z`, `jk_ewm90_top3_z`, `jk_spd_res_z`, `jk_horse_adj_z`, `jk_vs_delta_z`

---

## 2. Stage A：過去走シーケンス＋直接対決モデル（`SequencePairClashNet`）

対象：`src/keiba_causal_ml/stage_a/sequence_pairclash.py`

表記：`B` = バッチ（レース数）、`M` = 最大頭数スロット（既定 `18`）、`K` = 過去走数（既定 `8`）、`P = M * (M - 1) // 2`（既定 `153`、順序は `build_upper_pair_indices(M)` の `(pair_i, pair_j)` で `0 <= i < j < M`）。

### 入力テンソル形状

| 引数名 | 形状 | dtype | 説明 |
|---|---|---|---|
| `x_num` | `[B, M, n_num]` | `float32` | オッズ非依存の出走馬数値特徴（欠損は `0.0` 埋め） |
| `x_miss` | `[B, M, n_num]` | `float32` | `x_num` の欠損フラグ（欠損=`1.0`、有効=`0.0`） |
| `mask` | `[B, M]` | `bool` | 有効出走スロット（パディング枠は `False`） |
| `seq_x` | `[B, M, K, d_seq_in]` | `float32` | 過去走シーケンス特徴（既定 `d_seq_in=24`）。**index `0` が直近走（前走）、`K-1` が最古走** |
| `seq_mask` | `[B, M, K]` | `bool` | 過去走の有効ステップ（新馬などで過去走が0走の場合はすべて `False`。この場合も NaN を出さずに処理） |
| `pair_feat` | `[B, P, d_pair_feat]` | `float32` | 2頭間の対称ペア特徴（既定 `d_pair_feat=12`、入れ替えに対して不変な量のみ） |
| `race_ctx` | `[B, d_race_ctx]` | `float32` | レース共通文脈（距離・芝ダ・頭数・コース・馬場状態など、既定 `d_race_ctx=8`） |
| `x_cat` | `[B, M, n_cat]` | `int64` | 任意のカテゴリ特徴インデックス（`0` はパディング用、`cat_specs` 指定時のみ） |

### 出力辞書（`Dict[str, torch.Tensor]`）

| キー | 形状 | 説明 |
|---|---|---|
| `win_logits` / `win_probs` | `[B, M]` | 単勝ロジット・確率（有効出走馬で合計 `1.0`） |
| `place_logits` / `place_probs` | `[B, M]` | 複勝ロジット・確率（各馬独立シグモイド） |
| `pair_logits` / `pair_probs` | `[B, P]` | 馬連ロジット・確率（`use_harville_base=True` 時は対称 Harville 対数確率＋PairClash 残差、有効ペアで合計 `1.0`） |
| `valid_pair` | `[B, P]` | 両馬とも有効出走のペアマスク（`bool`） |
| `phys_pred` | `[B, M, n_phys_targets]` | ペース・走破タイム等の物理補助タスク予測値 |

---

## 3. Stage A：拡大窓アンサンブル（`CausalSimplexBlender`）

対象：`src/keiba_causal_ml/stage_a/causal_blend.py`

| 引数名 | 型 / 形状 | 説明 |
|---|---|---|
| `race_meta` | `DataFrame`（長さ `N_races`） | `race_date`（必須）と `label_available_at`（任意、省略時は翌日） |
| `model_probs` | `Dict[str, ndarray[N_races, N_outcomes]]` | 各構成モデルの確率行列（単勝は `M` 列、馬連は `P` 列） |
| `target_mask` | `ndarray[N_races, N_outcomes]` | 確定結果マスク（通常は1箇所 `1.0`、同着は該当全箇所 `1.0` を自動で均等重み化、中止レースは全 `0.0`） |

---

## 4. Stage B：四半期12ヶ月窓校正（`QuarterlySlidingStageB`）

対象：`src/keiba_causal_ml/stage_b/tfm_calibrator.py`

### 入力 DataFrame カラム（`calibrate_member_stream` / `fit_predict_with_adapter`）

| カラム名 | 型 | 必須 | 説明 |
|---|---|:---:|---|
| `race_id` | `str` | ○ | 16桁レースID |
| `race_date` | `datetime64` | ○ | 開催日 |
| `cutoff_ts` | `datetime64` | △ | 発走10分前の意思決定時刻（省略時は `race_date` を代用） |
| `selection` | `str` | ○ | 買い目キー（単勝・複勝は馬番 `"01"`、馬連は昇順2頭 `"0102"` など） |
| `odds` | `float` | ○ | 評価対象時刻の事前オッズ（発走10分前・5分前・3分前） |
| `base_p` | `float` | ○ | ベースライン確率（オッズから逆算した市場確率、または Stage A 確率。予測がベースラインと同じ値になっていないかの確認 `max|p_raw - base_p| > 1e-4` に使用） |
| `label_win` | `int` / `float` | ○ | 的中フラグ（`1` / `0`） |
| `return_mult` | `float` | ○ | 確定払戻倍率（1円あたり払戻額、ハズレ=`0.0`） |
| `label_available_at` | `datetime64` | ○ | 確定時刻（四半期開始 `qt` 未満の行のみ学習・校正に使用） |
| `refunded` | `bool` | △ | 返還フラグ（`True` の行は学習・校正から除外、省略時は `False`） |
| `p_raw`（任意名） | `float` | ※1 | `calibrate_member_stream` 呼び出し時の生予測確率（`fit_predict_with_adapter` 使用時は自動生成） |
| `p_raw_fit_at` / `p_raw_ready_at` | `datetime64` | △ | 列がある場合は、全行で `<= cutoff_ts` を満たすか検証（違反時は `ValueError`） |
| `feature_cols` | `float` | ※2 | `fit_predict_with_adapter` に渡す特徴量列群（Stage A 確率＋オッズ系特徴など） |

※1：`calibrate_member_stream` のみ必須。 ※2：`fit_predict_with_adapter` のみ必須。  
※時刻カラム（`race_date`, `cutoff_ts`, `label_available_at`, `result_available_at`, `model_freeze`, `model_max_teacher`, `p_raw_fit_at`, `p_raw_ready_at`, `quarter_starts`）はタイムゾーンなしの日本時間（tz-naive JST）を標準とします。`Asia/Tokyo` や UTC などタイムゾーン付きの時刻を渡した場合も、Stage A・Stage B・Policy 全モジュールの共通ヘルパーで日本時間へ変換してタイムゾーンを外したうえで比較するため、型不一致エラーは起きません。

### 出力 DataFrame カラム

`race_id`, `race_date`, (`cutoff_ts`), `selection`, `odds`, `base_p`, `p_cal`, `r_hat`, `mu_cal`, `er_cal`（`= odds * mu_cal`）

---

## 5. ポリシー・資金シミュレータ・監査（`policy` / `evaluation`）

対象：`src/keiba_causal_ml/policy/portfolio.py`, `src/keiba_causal_ml/evaluation/audit_metrics.py`

### 発走前フィルター（`attach_model_disagreement` / `build_blend_a_tickets`）

- 確定結果カラム（`return_yen`, `profit_yen`, `label_win`, `refunded`, `finish_pos`, `return_mult`, `payout_yen`）が1列でも含まれていると、`ValueError` で即座に停止します。
- `build_blend_a_tickets` は馬連候補（`er_cal`, `disagree_ratio`, 任意で `p_cal`）と単複候補（`er_model` または `er_cal`）を受け取り、`1R〜max_race_no`（既定 `9R`）、馬連の前日までの予測差75%点フィルター・`p_cal >= 0.005`・`odds <= 200.0`、単複の1レースあたり上位 `winplace_max_per_race` 点（既定 `2`）を適用して `ticket_leg`, `stake_yen` を付与した投票予定表を返します。

### 資金シミュレータ（`simulate_bankroll`）

| 入力カラム | 型 | 必須 | 説明 |
|---|---|:---:|---|
| `race_id` | `str` | ○ | 16桁レースID |
| `race_date` | `datetime64` | ○ | 開催日 |
| `cutoff_ts` | `datetime64` | △ | 同一日内の時系列ソートキー |
| `return_mult` | `float` | ○ | 1円あたり確定払戻倍率 |
| `refunded` | `bool` | △ | `True` のとき払戻=`stake`（純損益 `0`）。既定（`restore_refund_budget_intraday=False`）では当日の使用済み日次枠は戻さず、その日の終了時に週次枠のみ戻す（同日レースへの先読み防止）。当日中に即時戻したい場合は `restore_refund_budget_intraday=True` を指定 |

出力に追記されるカラム：`sim_stake_yen`, `sim_return_yen`, `sim_refunded`, `sim_fee_yen`, `sim_unbilled_gap_fees_yen`, `sim_net_balance_yen`。既定は `monthly_fee_yen=0.0`（馬券収支のみ）・`allow_negative_balance=True`（定額バックテスト比較用）です。残高不足時に定額購入を自動停止したい場合は `allow_negative_balance=False` を指定します。毎月の固定費を差し引いて試算したい場合だけ `monthly_fee_yen > 0` を指定してください（`charge_empty_months=True` のときは最終購入月のあとに購入ゼロの月が続いても `end_month` まで最終行へ合算して差し引き、`compute_net_account_metrics(n_months=...)` の結果と1円単位で一致します）。
