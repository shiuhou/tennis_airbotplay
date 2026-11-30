# AIRBOT 回球研究交接給 ChatGPT

交接日期：2026-11-30，Asia/Shanghai。工作目錄：`/home/dsa-cli/ceo_pj/airbot_tt`。

**目前沒有完成自主接球能力。使用者已手動暫停長程 Goal；本文件只交接，不授權自動恢復訓練。** 本次以 Goal 工具確認狀態為 `paused`；約 16:06 核對程序與 GPU，沒有本任務的 Isaac／BC／PPO 程序或 GPU compute process 在跑。兩個研究 subagents 已 interrupted，資料入口 subagent 已 completed。其他專案的 Docker 容器未動。

這是使用者指定的交接快照，不是第二份活動計畫。恢復工作後仍以 `.agents/plans/PLAN.md` 的 §0 維護下一步。本文數字來自既有報告及本次只讀核對；沒有為交接重跑訓練或物理驗證。

## 1. 最重要的結論，先別再誤判

使用者指出：「那些 32/32 合法回球都是直接發到拍上的，當然可以。」這個批評成立：舊合成題目是高反彈、Y 只有 ±15 mm 的窄來球。即使策略有動、zero-action 接不到，也不能證明它會看不同球路去移拍接球；同一套固定動作可能就夠了。

因此，三 seed 的 32/32 只保留為「窄題目的探索／更新／技能保留診斷」，**不算 M7 能力通過**。原先準備在這個窄題目上加 goal 的安排已撤下；goal 程式沒有實作，未使用的配置已移除。不能拿這些數字接著宣稱三目標能力。

最近改測位置、方向不同的 101 顆開發來球，得到以下實際結果：

| 策略 | 有效碰拍 | 合法回球 | arm_fault |
| --- | ---: | ---: | ---: |
| 原 BC 候選 2，seed 7101 | 3/101 | 0/101 | 8/101 |
| 原 BC 候選 2，seed 7102 | 11/101 | 0/101 | 5/101 |
| 原 BC 候選 2，seed 7103 | 2/101 | 0/101 | 5/101 |
| 對每顆球播放同一套 raw12250 合法動作 | 5/101 | 1/101 | 7/101 |

固定動作唯一接回的仍是 raw12250 本身。右側向外飛的 40 顆球，四種策略全部 0 次碰拍。這次總共 404 回合，沒有刪掉失敗，也沒有訓練。**目前尚無廣來球上的閉環合法回球優勢證據。** 這批測的是原 BC2，並非把窄題目的 R 模型移過來評估；不能混淆模型身分。

## 2. 使用者真正要完成什麼

主線是 PACE 遷移到固定六軸 AIRBOT。先學會看不同位置／方向的來球，自主移拍，合法回到對方任意半桌；再完成 M7 方法研究、M8 三目標條件化和 M9 本地可重現交付。

最終條件沒有降低：

- 目標中心 `(0.75, -0.45)`、`(0.75, 0)`、`(0.75, +0.45)` m，各框 `0.4 × 0.4` m。
- 三個獨立 training seeds；每 seed 一個讀 goal 的策略。同一策略依 goal 改變落點，不能用三套固定腳本替代。
- 每 seed 在凍結的最終測試集測 `1000 來球 × 3 目標`，合法回球率至少 80%，目標成功率至少 60%。另分目標、來球條件報告；拒絕、故障、漏接都在分母。
- 公平的 PACE 對照與必要消融；負結果保留，不要求所有方法都有正收益。
- 模型可重載，入口與配置能重跑，必要重建／受影響回歸、結果說明與代表性實測展示完成。

目前最終來球範圍、抽樣方法和 test manifest **尚未凍結**，M8 未實作，M9 未完成。舊五球、7511／7531 等已讀開發集，以及下述 101 顆 train 球，都不能充當未見的最終能力驗收集。

使用者希望恢復後能長時間自主研究、實作、訓練和修正，不要每輪問是否繼續，不要把候選失敗或階段報告當成總 Goal 完成。允許 subagents，但單張 GPU 由主 agent 排程。當前的手動暫停優先於這份長程授權。

## 3. 倉庫與授權邊界

本次實讀：分支 `main`，HEAD `8b76dd7e3bc0a10864ef7d8a2c9286a0ff00488a`，工作區有大量未提交修改。個人及團隊 main 此前已同步是既有交接事實；本次沒有 fetch、commit 或 push。

先依序讀：`AGENTS.md` → `engineering.md` → `.agents/docs/SPEC.md` → `.agents/docs/DESIGN.md` → `.agents/docs/ROADMAP.md` → `.agents/plans/PLAN.md` §0。工程入口見 `README.md`。長文件裡有大量歷史「停止／NOT_RUN」語句，須按日期和工作包判讀；舊的 6144 步、最多三候選、152 GPUh 等不再限制恢復後的整個長程研究，但每批仍須有樣本／時間上限、選模規則和停損。

允許的研究範圍包括本地程式／配置、BC／predictor／PPO、仿真資料、結果分析與有依據的候選切換。不授權付費雲、真機、commit／push、重寫歷史，以及變更已確認工具安裝／物理近似參數。

保護以下約束：六維關節策略主線；正常運動只走驅動，直接寫狀態限 reset／初始化；Actor 不可偷讀 teacher／Critic 真值；不放寬碰撞保護或成功規則；原 PACE 上游、來源和授權保持完整。控制適配確需變更，先說明證據和預期收益，再做受影響驗證。

未提交工作包含：

- 起始就存在的回球／PPO Markdown 設計，以及另一獨立 std 任務同步的 `doc/notes/bc_initial_std.md`、`deepmind_ppo.md` 和索引修改，必須保留。
- 新增 `src/airbot_tt/pace_ppo.py`、`configs/pace_return.json`、`pace_return_synthetic.json`、`pace_return_lower_noise.json`。
- 修改 `pace_env.py`、`pace_guidance.py`、`pace_bc.py`、`pace_serves.py`、`scripts/train_pace.py`、`run_airbot.py`、`contact_bc.py` 及相應既有測試／研究入口。
- SPEC／DESIGN／ROADMAP／README／研發筆記的同步修改。

不要用 `git reset` 或整包覆蓋回基線。歷史 receipt 的 source hash 不得改成目前 hash 來假裝相容；已有各批 protocol、來源映射和部分 `source.patch`，按該實驗證據處理。

## 4. 現在的實作是什麼

原方法來源為 `purdue-tracelab/PACE-ICRA2026`，commit `fdb192f8fff9f5ca54c4ec4a8441fda5174ca078`，清單在 `configs/pace_sources.json`。原 A–E 方法與本地 R 改良分開；R 的成敗不能直接歸因某一個改動。

固定六軸、960 Hz 物理、48 Hz 策略。主要 Actor 為 115 維（五幀觀測），Critic 為 200 維，六維 Gaussian raw action 經 nominal 附近 ±0.6 rad 的位置要求、限位及 `PositionCommand` 速度／加速度限制送給驅動。E 的提示模式另有 135 維 Actor；目前 R 沒有 goal 輸入，也沒有把新 predictor 當作已解決方案。

R 候選 `half-table-return-v1` 已實作、已訓練，不再只是設計：

```text
r = 5 × 實際合法事件 + 首次有效離拍時的 Q
    - 2 × 安全／非法接觸終止事件
    - 0.001 × dt × ||本步 raw action - 上步 raw action||²
```

`Q = 1 / (1 + D)`，最多 1 分；`D = (假想落點距整個對方半桌的距離 + 跨網側界超出量)/0.30m + 網高不足/0.10m`。使用同一重力／阻力預測離拍後自由飛行；對方半桌是 `[0,1.37] × [-0.7625,0.7625] m`，球心落桌高度 0.78 m，清網參考高度 0.9325 m。它是引導品質，不能冒稱真實成功。無跨網時按 0.1525 m 網高不足處理；模型不支援則 Q=0 並記原因。離拍最多給一次，真正合法由原事件機決定。沒有新增獨立碰拍分，miss／out／wrong_bounce 不另加終局負分。

PPO 配方：`gamma=.998`、`lambda=.98`、16 env × 96 步 rollout，2 epochs × 4 minibatches，固定 lr `1e-5`，clip `.2`，固定 std `.10`，entropy 0。先收 1536 次互動，以完整終止回合的 Monte Carlo return 預熱 Critic（10 epochs、lr `1e-4`），Actor／std 不動；再 fresh PPO optimizer。碰拍前以係數 `.02` 錨定原 Actor 均值，參考網路凍結。整批 KL 超 `.01` 停該批後續更新，最後超 `.02` 停該候選，保存真正更新後模型。

原桌球 PACE 實際 gamma／lambda 為 `.95`；AIRBOT 原配方轉為 `.95^(50/48) ≈ .94797`。這個時間換算沒有算錯，但對延後合法獎勵是否合適是研究問題。原 adaptive lr 不等於 KL early stop。

主要檔案責任：

| 檔案 | 接續時用途 |
| --- | --- |
| `src/airbot_tt/pace_guidance.py` | 半桌離拍品質；保留原 PACE teacher |
| `src/airbot_tt/pace_env.py` | 真事件、R 給分、觀測／reset、來球 bank 接入 |
| `src/airbot_tt/pace_ppo.py` | 固定 std、Critic 預熱、BC 錨定、KL 停止 |
| `scripts/train_pace.py` | `train_return`、R 重評和 `reevaluate_dynamic` |
| `src/airbot_tt/pace_bc.py` | 舊 Actor 資產核對與顯式研究初始化轉移 |
| `src/airbot_tt/pace_serves.py` | 原五球與新的 `DynamicServeBank` |
| `tests/pace_bank.py` | 按 ID 完整評估、分 batch、排除 padding |
| `tests/pace_bc_rollout.py` | 已知合法噪聲見證採集／重播 |
| `tests/pace_bc_refine.py` | 舊修正 BC 與新增 `legal-fit` 候選 |
| `tests/pace_recovery_probe.py` | 新合法動作的中途接管診斷 |

**重要未完成接口：** `DynamicServeBank` 已接進環境與完整開發評估，支援 `slow101`／`full201`；但 `train_return()` 目前仍直接建立 `FixedServeBank`，或接受固定窄合成分布。不能只把新 manifest 填進舊 R 配置就說動態課程能訓練；下一個有依據的訓練方案仍需完成這段接合。沒有進行動態 101 球 PPO 訓練。

## 5. 實際做過的研究與失敗

以下 seed 順序均為 7101／7102／7103。除另註，每個數字只對該列題目有效。JSON 的 `status=PASS` 常只表示程序、資料與重載成功，**不是能力通過**。

| 工作 | 實際結果 | 判斷與成本 |
| --- | --- | --- |
| 既有五球 BC 候選 2 | 自主碰拍 3/5、4/5、3/5，合法全 0 | 仍是五球接觸參考；原短 PPO 後降為 1/5、0/5、1/5 |
| `batch_01`，BC→R | 最後／重載碰拍 1/5、1/5、1/5，合法全 0 | 每 seed 98304 PPO＋1536 預熱；總 299520 transitions、2536.51 s。配方效用 FAIL，不原樣延長 |
| 有限動態路徑搜尋 | 26 次局部優化、22 條完整命令預檢接受、0 條預測清網 | 成功 CPU 程序 266.27 s；另有一次未量時的 TypeError。不能推論全域不可達 |
| `synthetic_01`，舊 A Actor→R | 窄題目合法 32/32、3/32、32/32 → 32/32、32/32、5/32 | 152064 transitions、1978.07 s。有改善也有退化，三 seed 穩定性 FAIL |
| `mean_sample_probe` | 同一 7103 最後模型，同 32 球，均值 5 合法，std=.1 採樣 32 合法 | 64 回合、32.09 s、0 更新；不能用採樣分數覆蓋均值評估失敗 |
| 低噪聲續訓 | std=.03、anchor=.0018；三 seed 最後／重載皆 32/32，中央框依次 0/32、32/32、0/32 | 7103 做 6 輪，7101／7102 各 1 輪即 KL>.02 停止；16896 transitions、301.23 s。仍只是窄題目 |
| `legal_witness_capture` | 原五球中 12250 的合法噪聲動作重現，保存動作再播也合法 | 10 回合、22.84 s、0 更新；取得一條可重播示範，不是穩定 Actor |
| `legal_bc_01` | 新示範加入後三 seed 碰拍 2/5、1/5、1/5；12250 全 miss | 每 seed 500 BC 更新，共 1500，51.40 s；能力 FAIL，未接 PPO |
| `legal_suffix_01` | 上列三模型在 250 ms 接管成功腳本，仍全部 miss | 自主／接管共 6 回合、35.13 s；0 可用修正樣本，沒有把失敗後綴當標籤 |
| `dynamic_course/baseline_01` | 原 BC 三 seed 合法全 0/101；固定動作 1/101 | 404 回合、155.52 s、0 更新；廣來球能力差距已直接量到 |

低噪聲三 seed 分散在 `lower_noise_01/R_7103`、`lower_noise_remaining/R_7101`、`lower_noise_7102/R_7102`。前兩個批次 root 報告退出 1，是下一 seed 初始化比較出錯；各已完成 seed 自身結果完整。先修了 reset 累積計數假失配，再修了整份 JSON 精確比較誤把浮點差當能力差（7102 最大落點差約 0.512 mm、分類全同）。目前完整分母、球身分、hit／outcome／net／target 分類仍核對，數值差另記；歷史 FAIL 不改寫。也不能把它說成已證明跨程序逐 bit 物理重現。

唯一合法噪聲見證來自另一獨立 std 工作包：原 BC7102、raw12250、repetition0、std=.1，NumPy key `[8400,7102,12250,0]`，先轉 float32 再乘 std。保存了 52 個首回合的 pre-step 觀測／raw action／球態／tick，以及其他四球失敗。檔案 SHA256 為 `233bc95b4d27f85a1180845b21853e080ab970b43ef78b047123711e968477e8`。

`legal_bc_01` 用原 792 筆資料中其他四球的 683 筆，替換 raw12250 的舊 109 筆為合法 episode 的 52 筆，共 735 筆；每球權重 .2，各自從 BC2 起步，500 步 cosine lr `1e-4→1e-5`。loss 降低並沒有變成閉環成功。後續 250 ms 接管也失敗，僅能說「這個時點、這些偏離狀態，這條固定後綴救不回」，不能說所有恢復策略都不可能。

另一獨立 std 任務已結束：原 A 配方只改 learnable 初始 std `.3→.1`，150 噪聲回合、18432 PPO transitions。噪聲碰拍 16/50、11/50、9/50，只有上述一球合法；PPO 最後碰拍 1/5、2/5、2/5，合法全 0。詳見 `doc/notes/bc_initial_std.md`。其實作在 `/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt`；主線只同步相關文件，不要誤以為所有程式已合併。

## 6. 新來球課程的範圍與限制

`dynamic_course/manifest.json` 從既有 DeepMind 審查資料產生，沒有按策略成功挑球。原始來源 15792 筆，低旋／己方反彈／既有任務邊界篩得 343 筆；沿原 raw-ID 分割為 train201／validation69／已審閱 test73。原始 spin 保留在 metadata，仿真仍採零旋近似，不能冒稱實際有旋球能力。

以 train 初速度中位數 `5.056000793263065 m/s` 取較慢 101 筆作第一階段，再保留 full201 擴展。按反彈左右位置 × vy 正負分四格，slow101 數量 45／8／8／40，full201 為 87／15／21／78。訓練抽樣設計四格各 25%、格內均勻；評估每 raw ID 一次，**不能用四格等權重新加權，把總成功率美化**。

baseline 對每顆新球播放同一條 12250 的 52 步動作，超過長度就 hold 最後 action，尾段步數另記；沒有使用原採集 batch 中那個 env reset 後的新回合動作。這是比 zero-action 更直接的固定動作參考，仍不是所有可能固定策略的最佳值。

41 個 raw ID 在四種策略下都分類 out，是下一步的線索；尚不能說這些球不可達，也不能據此刪出分母。課程 manifest 建立時的 `runtime_status` 是當時快照，之後評估已完成；不要改已綁 hash 的 manifest 來更新文字，現況看 baseline 報告和 PLAN。

## 7. 下一步要解的問題，不是繼續亂掃 PPO

恢復後先回答「為什麼連碰到不同方向的球都做不到」。現在有三種值得區分、尚未證實的解釋：

1. **示範／閉環狀態覆蓋不足。** 舊五球都朝中線，BC 學到的動作不涵蓋右側向外等球路；單條合法噪聲軌跡也未變成可自主重現的技能。
2. **raw action 與實際指令的差別。** 動作經限幅、速度／加速度限制及控制記憶才變成運動。隨機成功軌跡的 raw-action MSE 可能不是最有用的模仿目標；目前沒有證明 command-aware 模仿一定有效，也沒有實作它。
3. **準備姿態與反應時間。** 原 ready 為高反彈題目服務，對較低、側向的真實初態是否留足可用時間，需要少量代表球的幾何／動態證據。局部 IK 找不到不是不可達證明；也沒有授權直接改工具安裝或物理。

暫停前分給 `return_ppo` 的 prefix／PositionCommand 分析、`review_long_goal` 的 ready／時限分析都未在本次取得完成交付；兩者已 interrupted。不要把待研究假設寫成 agent 已確認的根因。已落盤的 `analysis/bc_policy_shift.json` 只分析原 BC 訓練示範觀測上的動作偏移，不是新策略真實閉環資料。

合理的接續次序是：

1. 直接讀下節已有 traces／motion／101 球逐 ID 結果，選一個真正會改變實作決定的瓶頸。必要時才補少數代表球，不重做 Foundation 或整輪來源驗證。
2. 選一個有依據的候選，事前寫清樣本／時間預算、保留的舊能力、完整評估分母、選模與停損。若走動態課程，先補上現有 R runner 的資料接合；若走示範修正，標籤必須在實際偏離狀態驗得成功。
3. 做最小必要修改和受影響檢查後就實際訓練。看自主碰拍、實際合法率、fault、各球路的失敗和策略偏移，不能只看 reward／loss。
4. 原五球結果保留，101／201 完整開發分母保留，並與同來球固定動作比較。正式測試分布另行事前凍結，不能把容易課程偷換成最終目標。
5. 真正動態回球有進展再做 goal、PACE 公平對照／消融和 M9。候選失敗則結束該候選、依證據接下一個，恢復後不因報告寫完就停止整個 Goal。

## 8. 關鍵證據與模型在哪裡

以下 `R/` 代表 `/home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/return_study/`；它只是本文縮寫，不是 shell 環境變數。

| 位置 | 內容 |
| --- | --- |
| `.agents/runs/foundation/m7/deepmind_five/refinement/candidate_2/` | 原 BC2 三 seed `actor_7101.pt` 等、資料、初始化及三 seed 結果；不要用後續失敗 Actor 替代這個參考 |
| `R/batch_01/{results.json,protocol.json,R_7101/result.json,...}` | 五球 R 失敗、逐輪 learning.jsonl、episodes.jsonl、最後 policy.pt |
| `R/synthetic_01/` | 三 seed 窄題目初始／最後／重載、學習曲線、來源 |
| `R/lower_noise_01/`、`R/lower_noise_remaining/`、`R/lower_noise_7102/` | 低噪聲三 seed 的不同完成批次與失敗 root 紀錄 |
| `R/legal_witness_capture/{noise_witness.json,noise_witness.pt,noise_witness_protocol.json}` | 可重播合法動作和完整失敗分母 |
| `R/legal_bc_01/{results.json,protocol.json,dataset.pt,actor_7101.pt,...}` | 三 seed 合法 BC 候選失敗；不能當成成功初始化 |
| `R/legal_suffix_01/{probe.json,traces.npz,candidates.pt,protocol.json}` | 六個接管／自主回合，0 可用新樣本；prefix、控制記憶資料 |
| `R/dynamic_course/manifest.json` | 343 筆來源／分割、slow101／full201 成員、四格抽樣；SHA256 `94642bdca32cafd4f1f71e466b216e0ccfbb085cfac8f1cae1325db715948328` |
| `R/dynamic_course/evaluation.json` | 已執行的完整 404 回合 baseline 規格 |
| `R/dynamic_course/baseline_01/results.json` | 四種策略全部逐球結果、四格統計、motion、來源 |
| `R/dynamic_course/baseline_01_launch.json` | 正式入口完成／退出碼 0 |
| `R/analysis/bc_policy_shift.json` | BC 固定訓練觀測上的離線偏移分析，限制如上 |
| `.agents/runs/foundation/deepmind_audit/forward_witness/` | 有限動態搜尋負結果 |
| `doc/notes/return_reward_ppo.md` | R 設計、資料流、已完成實驗和限制 |
| `doc/notes/pace_pipeline.md`、`pace_rewards.md` | 原 PACE 核查；不要從 PPO 類別預設值誤讀任務配置 |
| `doc/notes/deepmind_ppo.md`、`bc_initial_std.md` | BC 歷史和獨立初始噪聲對照 |

`.agents/` 除 `docs/` 外不追蹤；只拿 Git 倉庫不會自動得到這些模型和資料。ChatGPT 若無本地主機存取，不能聲稱已讀上述檔案，需由使用者提供必要檔案內容；不要據本文假造新的執行結果。

## 9. 執行環境、成本和容易再踩的坑

現有 Isaac Lab 2.1／Isaac Sim 4.5 固定 Docker image：`sha256:9c5b00fb775c65913f78f22eadb56912853c1f9f1c38828e53fb99369e29c49e`。使用既有 `run.sh`；它用本機實際 `id -u`／`id -g` 設容器身分，並以 run token 和報告確認完成。這台實讀 uid1001／gid1002，先前硬寫 1000／1000 造成 cache 權限及 Kit 啟動失敗。不要重裝工具或以錯誤 uid 建新快取；既有輸出目錄／protocol 拒覆寫時另用清楚的新批次，不改舊證據。

下例只供恢復後確實需要重建該 baseline 時參考，**交接沒有執行，當前也不需要重跑 404 球**。`recheck` 輸出必須不存在，當前 source 若不同須先核對契約：

```bash
cd /home/dsa-cli/ceo_pj/airbot_tt
./run.sh --mode pace-eval \
  --pace-checkpoints .agents/runs/foundation/m7/deepmind_five/refinement/candidate_2 \
  --pace-study-config .agents/runs/foundation/m7/return_study/dynamic_course/evaluation.json \
  --pace-output .agents/runs/foundation/m7/return_study/dynamic_course/recheck \
  --pace-envs 16 --device cuda:0 --headless \
  --report .agents/runs/foundation/m7/return_study/dynamic_course/recheck_report.json
```

已記錄的本次 R 主研究成本：PPO／Critic 預熱共 **468480 transitions**，另合法 BC 共 **1500 Actor 更新**；含所列流程內評估及額外 probe／見證／suffix／動態 baseline，已量時 **5112.81 秒，約 1.420 GPU 程序占用小時**。這不是 GPU 利用率積分，未含 Kit 啟動及中斷批次的部分初始評估；不能說是完整總耗費。CPU 搜尋 266.27 秒及小側目標查詢約 2.63 秒另列，另有未量時失敗。歷史 A／BC 預訓練、另一 std 工作包成本另列，並非免費初始化。

目前保留的 CPU／接口 PASS 只支持修改範圍；沒有重跑完整 Foundation／七 GPU 關卡，也沒有以此假報能力。新來球入口已有 11 項定向 CPU 檢查及一項快慢回合／padding 檢查的既有 PASS；404 回合 baseline 是後續真實評估。這次交接只核對檔案、報告、Goal／程序狀態與文件連結。

## 10. 給接手者的直接要求

請先承認目前仍未學會使用者要的動態回球。不要再拿球送到拍附近的 32/32 作主要進度，也不要把新增測試、文件或來源驗證當成能力提升。下一次恢復時，利用現有資料選出最有根據的一個瓶頸，接著做最小修改、實際訓練和完整能力比較；不要重新從頭審查整個仿真工程。根因未證實就明說假設，沒有跑就寫 NOT_RUN，程序成功但能力失敗就直接寫 FAIL。

**本次停在使用者手動暫停，沒有把長程 Goal 標成 complete，也沒有留下背景訓練。**
