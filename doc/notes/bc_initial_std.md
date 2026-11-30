# BC → PPO：只改初始 Gaussian std 的有界對照

本工作包檢查一個具體問題：**既有 BC 已能自主碰到三至四顆開發球，接上原 PPO 後反而退化；若只把探索分布的初始標準差由 `.3` 降為 `.1`，能否保住接觸並改善回球？** 實測已完成：固定BC碰拍由6/7/8升至16/11/9（各50），但PPO最後仍只有1/2/2（各5），三seed都未保住原BC能力。噪聲診斷有1次合法回球，PPO訓練與均值評測仍為0；完整結果與更新診斷見第8節。

這是固定五個既有 train 案例的診斷。它沒有改成末端控制、沒有更換 PACE 教師、沒有重新擬合 BC，也沒有把其他聊天的 R 回球獎勵研究混入比較。工程程序 PASS、接觸保留與合法回球是三個不同的判定。先前研究與候選修正的來由見[DeepMind 五球 BC／PPO 筆記](deepmind_ppo.md)；原 reward 與 PPO 來源解說見[獎勵筆記](pace_rewards.md)及[資料流](pace_pipeline.md)。

## 1. 起點與唯一變因

比較的起點是 `8b76dd7e3bc0a10864ef7d8a2c9286a0ff00488a`，實作在隔離工作樹進行；原工作樹中的長程 R 研究與 GPU 程序另行排程。本工作包保留原固定工具、桌端站位、ready 姿態、960 Hz 物理、48 Hz 策略、六維關節 residual 及 115／200 維 actor／critic。

| 項目 | 歷史基線 | 本次候選 |
| --- | --- | --- |
| BC Actor | 候選2，各 seed 固定最後模型 | 同一檔案、同一權重 |
| Gaussian 初始 std | 六維各 `.3` | 六維各 `.1` |
| std 後續更新 | 原 PPO 可學參數 | 同樣可學；不凍結 |
| 其他 PPO | 原官方 PPO 與既有配方 | 相同 |
| 任務／reward | 固定五球、A 組 | 相同 |
| 新增紀錄 | 原本缺完整 rollout | 加入 reward／GAE／std 的觀察性紀錄 |

若把 `.1` 同時固定、拿掉 entropy、增加 Critic 預熱或 BC loss，就會多改研究因素。因此本次仍保留 entropy `.006`、初始 lr `1e-5` 與原 adaptive schedule、clip `.2`、5 epochs ×4 minibatches、24步 rollout；`gamma=lambda=.95^(50/48)≈.94797`。網路仍為512→512→128，沒有引入 R 組的高 gamma／固定 std／Critic 預熱等配方。

原 action scale 每軸 `.6 rad`，所以限幅前位置目標的探索標準差由約 `.18 rad` 降為 `.06 rad`。這只是 Gaussian action 經 scale 的數值，不能當作實測關節位移、拍面位置誤差或真正接觸速度。

## 2. 五球與歷史結果到底代表什麼

固定順序為 **9378、10818、5255、12250、14852**，全部來自已檢視的 train 側，沒有位置／速度新擾動。manifest 保留原始資料與旋轉資訊，這份既有 AIRBOT 適配實際採零初始旋轉；不是原始資料完整物理重現，也不是獨立 held-out。

bank SHA-256：`175d003b1d6b4d09dee24deb0502f28fd53c71a7c2cd3608f8f43c396b9e35da`。來源與轉換細節留在既有 manifest，不另複製資料。失敗、fault、柄區接觸與漏接全部留在分母。

### 2.1 三個 training seeds 的舊基線

| seed | 候選2自主／重載有效碰拍 | BC 加 `.3` 噪聲碰拍 | 原 initial 加 `.3` 噪聲碰拍 | BC 接原 `.3` PPO 最後／重載碰拍 | 合法回球 |
| --- | --- | --- | --- | --- | --- |
| 7101 | 3/5 | 6/50 | 0/50 | 1/5 | 全0 |
| 7102 | 4/5 | 7/50 | 0/50 | 0/5 | 全0 |
| 7103 | 3/5 | 8/50 | 0/50 | 1/5 | 全0 |

噪聲50球是同seed的五球各10次重複，不能當50個獨立 training seeds。三個BC模型是三個訓練重複；五球也沒有因多次評估就變成新的驗證集。原300球包括 original／refined BC 兩種模型；本次只補 refined BC 的 `.1`，所以新噪聲預算是150球。

### 2.2 舊自主／重載逐球分類

下表的「hit」是曾發生一次有效拍面接觸，與終局 outcome 分開。`out` 既可能在接觸後發生，也可能完全沒有效接觸；只看終局字串無法替代 hit 欄位。歷史最後與重載的分類一致；內部 serve 流水號不同，不要求跨重載保持該序號。

| seed | raw ID | BC 初始 hit | BC 初始 outcome | 原 `.3` PPO 最後 hit | 原 `.3` PPO 最後 outcome |
| --- | --- | --- | --- | --- | --- |
| 7101 | 9378 | 是 | `out` | 是 | `out` |
| 7101 | 10818 | 否 | `miss` | 否 | `miss` |
| 7101 | 5255 | 是 | `wrong_bounce` | 否 | `out` |
| 7101 | 12250 | 是 | `wrong_bounce` | 否 | `miss` |
| 7101 | 14852 | 否 | `miss` | 否 | `miss` |
| 7102 | 9378 | 是 | `wrong_bounce` | 否 | `arm_fault` |
| 7102 | 10818 | 是 | `wrong_bounce` | 否 | `miss` |
| 7102 | 5255 | 是 | `wrong_bounce` | 否 | `out` |
| 7102 | 12250 | 是 | `wrong_bounce` | 否 | `miss` |
| 7102 | 14852 | 否 | `miss` | 否 | `miss` |
| 7103 | 9378 | 否 | `miss` | 否 | `miss` |
| 7103 | 10818 | 是 | `wrong_bounce` | 否 | `miss` |
| 7103 | 5255 | 是 | `wrong_bounce` | 是 | `wrong_bounce` |
| 7103 | 12250 | 是 | `wrong_bounce` | 否 | `miss` |
| 7103 | 14852 | 否 | `miss` | 否 | `miss` |

### 2.3 舊 `.3` 噪聲逐球分母

每格都是10次、原 original Actor 每球皆0/10有效碰拍；所有噪聲回合合法回球均0。下表完整列出 refined BC 的終局，方便新 `.1` 逐球配對，避免只報三個總數掩蓋某球改善或退化。

| seed | raw ID | refined BC hit／10 | outcome 計數 |
| --- | --- | --- | --- |
| 7101 | 9378 | 0/10 | `miss` 4、`unexpected_contact` 3、`arm_fault` 3 |
| 7101 | 10818 | 2/10 | `miss` 8、`out` 2 |
| 7101 | 5255 | 3/10 | `wrong_bounce` 3、`out` 6、`unexpected_contact` 1 |
| 7101 | 12250 | 0/10 | `miss` 9、`unexpected_contact` 1 |
| 7101 | 14852 | 1/10 | `miss` 9、`wrong_bounce` 1 |
| 7102 | 9378 | 1/10 | `wrong_bounce` 1、`miss` 5、`unexpected_contact` 3、`arm_fault` 1 |
| 7102 | 10818 | 3/10 | `miss` 7、`out` 3 |
| 7102 | 5255 | 1/10 | `out` 7、`unexpected_contact` 3 |
| 7102 | 12250 | 1/10 | `miss` 9、`wrong_bounce` 1 |
| 7102 | 14852 | 1/10 | `miss` 9、`wrong_bounce` 1 |
| 7103 | 9378 | 1/10 | `wrong_bounce` 1、`miss` 2、`arm_fault` 4、`unexpected_contact` 3 |
| 7103 | 10818 | 3/10 | `miss` 7、`wrong_bounce` 2、`out` 1 |
| 7103 | 5255 | 0/10 | `out` 9、`unexpected_contact` 1 |
| 7103 | 12250 | 2/10 | `miss` 8、`wrong_bounce` 2 |
| 7103 | 14852 | 2/10 | `miss` 8、`wrong_bounce` 1、`out` 1 |

### 2.4 原 `.3` PPO 的實際訓練互動

每seed16環境×16次update×24步＝6144 transitions，三seed合18432；每seed320次 Adam 更新。固定最後checkpoint，未依五球結果挑中間較好的模型。流程 wall time 約402.42秒，包含評估／保存，不是純GPU kernel計量。

| seed | 完成訓練回合 | 曾有效碰拍 | 合法 | arm_fault | 第一次更新前 rollout 的 raw action 限幅比例 |
| --- | --- | --- | --- | --- | --- |
| 7101 | 109 | 13 | 0 | 3 | 12.2396% |
| 7102 | 112 | 6 | 0 | 15 | 10.4167% |
| 7103 | 111 | 23 | 0 | 2 | 12.3698% |
| 合計 | 332 | 42 | 0 | 20 | 各seed分報 |

未完成片段的互動仍包含在18432 transitions，但不放入「完成回合」分母。第一個24步 rollout 只有0.5秒，三seed當時都還沒有完成回合；不能把這個0當零接觸率，也不能說0.5秒外的獎勵完全不進學習。較高raw action限幅比例是待檢查的線索，尚不是BC退化的因果結論。

## 3. 本次 A reward 的精確定義

策略步 `t` 的原始動作是六維 Gaussian 抽樣 `a_t`，`a_(t-1)`在reset時清為0。每策略步 `Δt=20/960=1/48 s`，A的reward為：

```text
r_t = 1 · H_t + 5 · L_t − 1 · F_t
      − 0.001 · Δt · Σ_j (a_t[j] − a_(t−1)[j])²
```

`H_t`為這個策略區間第一次有效拍面接觸事件；`L_t`為本回合實際合法回到對方桌面的終局；`F_t`只對`arm_fault`終局為1。這三個事件分不乘dt，動作變化成本乘實際策略dt。`unexpected_contact`、`out`、`wrong_bounce`、`miss`沒有另外的A事件扣分，但仍算任務失敗；不能把負分少說成合法回球能力進步。

**成本用的是傳入環境的 raw action，先於 `PositionCommand` 對每軸 `[-1,1]` 的限幅。** PPO storage同樣保存raw action與原分布log-prob；不能拿限幅後action重算log-prob或把成本默認為飽和後的差。實際驅動還受位置、速度、加速度限制，因此raw action、要求位置、施加位置與實測關節位置須分辨。

A不領apex引導或離拍return guidance。共用診斷仍可能計算`guidance_sum`，舊history也有`hit_reward_sum`；它們不是A獲得的分數。新`reward_components`從上述原式旁讀取contact、legal_return、action_rate、fault，沒有更改原reward加法或為了紀錄改動控制。

### 3.1 舊 reward 依接觸／未接觸回合重算

舊檔沒有逐步四分項，但有每個完成episode的reward、hit與outcome，因此能依A原式還原：

```text
smooth_episode ≈ recorded_return − hit − 5·legal + arm_fault
```

近似符號只表示浮點累加殘差；沒有從平均reward猜advantage。表中所有legal事件分均0；「總回報」是未折扣episode reward總和。

| seed | 分組 | 回合數 | contact分總和 | fault分總和 | smooth總和 | smooth均值 | 總回報 | 平均回報 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7101 | 有hit | 13 | 13 | 0 | -0.01348442 | -0.00103726 | 12.98651558 | 0.99896274 |
| 7101 | 無hit | 96 | 0 | -3 | -0.09315238 | -0.00097034 | -3.09315238 | -0.03222034 |
| 7102 | 有hit | 6 | 6 | 0 | -0.00576586 | -0.00096098 | 5.99423414 | 0.99903902 |
| 7102 | 無hit | 106 | 0 | -15 | -0.10313831 | -0.00097300 | -15.10313831 | -0.14248244 |
| 7103 | 有hit | 23 | 23 | 0 | -0.02374589 | -0.00103243 | 22.97625411 | 0.99896757 |
| 7103 | 無hit | 88 | 0 | -2 | -0.08704903 | -0.00098919 | -2.08704903 | -0.02371647 |
| 三seed | 全部有hit | 42 | 42 | 0 | -0.04299617 | -0.00102372 | 41.95700383 | 0.99897628 |
| 三seed | 全部無hit | 290 | 0 | -20 | -0.28333972 | -0.00097703 | -20.28333972 | -0.06994255 |
| 三seed | 全部 | 332 | 42 | -20 | -0.32633589 | -0.00098294 | 21.67366411 | 0.06528212 |

42個hit回合是28個wrong_bounce及14個out，沒有arm_fault；290個no-hit回合含203 miss、45 out、22 unexpected_contact、20 arm_fault。這支持「平滑成本遠小於一次碰拍事件分」，不支持把平滑成本當作已證實的退化根因。它也沒有證明hit附近的GAE必為正：舊資料未保存整段value、逐transition reward與advantages，**無法事後還原舊GAE或精確credit assignment**。

## 4. 為何能比較歷史來源與新工作樹

舊 `.3` PPO是在E-frozen／E-mean整合前執行；現在HEAD包括整合後程式。只改舊receipt的hash讓它通過，會把「歷史驗證」錯標成現在的驗證，因此本工作包採顯式映射。

本地`initial_std/baseline_audit.json`重算候選2與舊PPO的38份證據hash，皆與既有E整合獨立驗證輸入一致；三BC Actor與各PPO最後checkpoint亦各自綁定原報告。更進一步，從Git物件庫取回三份**完整歷史bytes**，SHA與原protocol／integration before manifest完全相等，另存`initial_std/historical_source/`。這不是根據今天的程式猜回舊版本，也不是只靠文件聲稱E不影響A。

| 歷史檔案 | Git blob OID | 歷史 SHA-256 |
| --- | --- | --- |
| `scripts/train_pace.py` | `17b9d1ef06d70a4c2e85bb664da76d4d7c9818c6` | `ea1e8c34c552ed2dd994b153e1bc34c206b0024dfaec934f893844a36ebca190` |
| `src/airbot_tt/pace_env.py` | `394accfe52347bc2ff34f9163a90e77c1d55525c` | `120efc7ddd1d17f17037dc929d474821fa38066f68ad37e81afa107f9ad35859` |
| `src/airbot_tt/pace_predictor.py` | `24de701da2cc0399a57dd0b36d6f482ed00e86c7` | `b426859ce76981da7740c0fbae1f86722e7e5fb456a9f58e7f71dedf907e47be` |

源碼審閱確認：A的provider均為None，E新分支不執行；robot／ball構建、驅動、碰撞事件、reset、基礎觀測與A reward保留。新增hint counter只是診斷，不進A的actor／critic／reward／command，也不抽RNG。HEAD的`update_ppo`在A只呼叫一次原`algo.update()`；`original_ppo`與基本`evaluate`的AST相同。既有E整合另外實測60球固定模型重播，四代模型三seed的逐球分類均重現。

所以本次有「相同設定與A行為路徑的可比性」依據；**不宣稱兩代來源的整段隨機訓練已逐位重播**。原初始隨機Actor更早期的runner來源問題，也不能與本次成功取回的refinement `.3` runner混為一件事。新協定保存HEAD、實際source hashes、必要tracked diff、新harness原bytes及歷史輸入hash；舊驗證器維持嚴格，不因新研究放寬。

## 5. 初始化次序：先驗原狀，再改std

[Actor轉移程式](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/src/airbot_tt/pace_bc.py)與[runner](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/scripts/train_pace.py)把順序明寫，避免初始化檢查本身引入第二變因：

1. 依7101／7102／7103重設Torch與CUDA RNG，建立原115／200維ActorCritic，先用歷史std `.3`。
2. 逐張量確認完整初始policy，包括原Actor、Critic與std，和對應舊initial完全相同。
3. 只載候選2的Actor，核對來源、seed、shape、dtype、有限值及資料／protocol；Critic與std必須仍等於原initial。
4. 明確把`policy.std`六個值改為`.1`，記錄before／after與`requires_grad=True`，要求其餘張量不變。這是研究變因，不能先改std再讓歷史驗證器容忍不一致。
5. 初始化載檔／核對前後保存並恢復Torch／CUDA RNG，不能因驗證多耗一段訓練取樣序列。
6. 先以確定性均值策略完整評五球，逐球比對舊BC initial的hit／outcome。std只影響抽樣，不應改變這次均值行為。每個seed需先核對才進PPO。
7. 恢復原bank／serve與取樣RNG，再建立fresh PPO optimizer；沒有沿用BC Adam動量、沒有Critic預熱。接著才收第一個on-policy rollout。

## 6. 兩層診斷與實際資料流

### 6.1 固定BC的閉環噪聲配對

[noisy_evaluation](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/scripts/contact_bc.py)在每個策略步重新讀**自己當下的真實觀測**算BC均值，然後加`std×standard_normal(6)`。每顆球、seed、重複次數的stream固定為：

```text
SeedSequence([8400, training_seed, raw_id, repetition])
```

新`.1`沿用舊`.3`的standard-normal stream；配對的是相同key與標準常態抽樣，不是強迫兩條策略看到相同狀態或有相同episode時長。不能離線固定一條舊Actor輸出再加噪聲，否則少了探索改變觀測後的閉環反應。

這個diagnostic直接使用`Actor mean + .1×外部NumPy draw`；模型內的`policy.std`不參與這次加噪聲，整個policy state連同原std `.3`都保持不變。真正覆寫模型std為`.1`且繼續學習的是下一層PPO，不能把兩者混寫。

每seed5球×10repetitions=50 scored episodes，三seed共150。16環境中只計預定五球，其餘11個padding環境不進分母；快失敗也不能替換尚未結束的預定球。這層不建立optimizer、Actor／Critic／std張量不變。它能回答「同一BC在此噪聲尺度下的接觸耐受性」，**不能單獨回答PPO能否改善**，也不作否決後續PPO的門檻。

### 6.2 初始std單因素PPO

固定三seed各6144 transitions，共18432，16次完整update，只用最後checkpoint；初始、最後、重載均確定性評原五球。訓練中每個環境互動都計入transitions；完成回合率只用真正完成的episode；初始／最後／重載評估各有固定15球分母，與訓練完成回合分開報。

```text
bank／reset → 原115維觀測 → BC初始化Actor抽raw Gaussian action
            → PositionCommand限幅與有界插值 → 20個PhysX子步
            → 真接觸／終局 → A原reward＋分項旁讀
            → terminal observation先保存 → 按需局部reset
            → timeout末態bootstrap一次 → storage／GAE
            → 更新前複製診斷 → 原官方PPO更新
```

新紀錄不再只保留episode總分：每步存raw ID、serve ID、elapsed、prehit／contact／done、四分項reward與timeout補值；rollout另存values、returns、advantages、raw_advantages=`returns−values`、mu／sigma、raw actions、log-prob、observations、最後value及gamma/lambda。快照在`compute_returns`後、官方`update()`清storage前複製到CPU；不重新抽樣或重算舊observation。

`advantages`是官方對本rollout正規化後的逐transition GAE，`returns`也不是未折扣episode總reward。summary中的contact_step、prehit_step、all_steps是不同遮罩；第一輪若沒有contact step，該欄必須保留空樣本，而不是填0偽裝平均advantage。後續按完整episode重分hit／no-hit時，必須用env＋serve ID接回跨rollout片段，不能只用當步contact旗標代替整球分組。

此外分開記raw action限幅比例、每joint std、Gaussian entropy、KL、實際learning rate、PPO clip fraction及關節追蹤；正常步state write只可來自必要的局部reset。這些資料用於分辨探索接觸覆蓋與更新後均值退化，不能靠單一KL或reward曲線替代任務指標。

## 7. 入口、證據與執行邊界

實作入口為[研究harness](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/tests/pace_initial_std.py)、[runner](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/scripts/train_pace.py)、[CLI](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/scripts/run_airbot.py)、[Actor轉移](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/src/airbot_tt/pace_bc.py)及[環境分項紀錄](/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt/src/airbot_tt/pace_env.py)。harness只負責freeze與固定BC noise；PPO沿生產runner，不另寫PPO。

先進入上述隔離工作樹；在相容的既有Isaac Python／Lab啟動環境內，入口形式如下。`freeze`需先備妥baseline audit、歷史source與CPU執行證據；既有protocol／結果禁止覆寫。以下是本工作包的呼叫契約，不會在閱讀筆記時自動執行或額外授權新一輪訓練。

```bash
python tests/pace_initial_std.py --stage freeze \
  --output /home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/initial_std \
  --historical-root /home/dsa-cli/ceo_pj/airbot_tt

python tests/pace_initial_std.py --stage noise \
  --output /home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/initial_std \
  --headless --device cuda:0

python scripts/run_airbot.py --mode pace-ab --headless --device cuda:0 \
  --pace-envs 16 --pace-groups A \
  --pace-serve-bank /home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/deepmind_five/manifest.json \
  --pace-actor-init /home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/deepmind_five/refinement/candidate_2 \
  --pace-initial-std-study /home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/initial_std/protocol.json \
  --pace-output /home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/initial_std/ppo \
  --report /home/dsa-cli/ceo_pj/airbot_tt/.agents/runs/foundation/m7/initial_std/ppo_report.json
```

實際容器命令、固定image、唯讀歷史root與可寫輸出掛載、開始／結束時間、exit code留在本地execution receipt；啟動相容問題須依這些實際紀錄判斷，不把Python函式存在當Kit已跑通。本輪未中斷另一聊天的GPU程序；後續共享競爭如實列入成本限制，沒有據此改變仿真／控制設定。

本地證據根目錄為`.agents/runs/foundation/m7/initial_std/`：

| 檔案 | 責任 |
| --- | --- |
| `baseline_audit.json`、`historical_source/` | 歷史來源重建、逐球基線、reward重算與比較限制 |
| `protocol.json`、`source.patch`、harness歸檔（`.source.txt`） | 事前凍結的設定、當前source與harness身份 |
| `cpu.log`、`cpu_execution.json` | targeted CPU契約測試與真實退出 |
| `noise.json`及noise execution/log | 新150球噪聲結果、配對key、模型未變；只有實際完成後才存在完整結果 |
| `ppo/A_<seed>/initial.pt`、`initial_evaluation.json` | 更新前policy及同球相容性 |
| `ppo/A_<seed>/rollouts.pt`、`learning.jsonl` | 更新前逐步診斷及每update學習／std紀錄 |
| `ppo/A_<seed>/policy.pt`、`result.json` | 固定最後模型、真實訓練回合與最後／重載評測 |
| `ppo_report.json`及PPO execution/log | 三seed整批完成狀態、成本與退出 |

### 7.1 啟動排查保留的負結果

噪聲診斷在真正計分前有三次啟動失敗，每次都是0 scored episodes、0 PPO更新，不能算進150球結果，也不能只寫成「重試後成功」而省略原因。第一個入口的finally關閉流程掩蓋原始trace；第二次wrapper被同名歸檔`.py`遮蔽import；第三次完整trace才定位到生成racket URDF的目錄掛載為唯讀。

處理限啟動與掛載：歸檔harness改用`.source.txt`避免module shadow，wrapper明確指定tests路徑，生成racket／USD採獨立可寫cache。已凍結的研究source與protocol沒有為此修改；歷史root仍按唯讀輸入保護。啟動log與execution receipt各自保留真實退出狀態。成功啟動後另有共用GPU競爭，因此這輪wall time只記成本，不用於`.1`／`.3`的速度比較。

## 8. 實測結果與決策（2026-11-30，工作包完成）

**降低初始探索幅度增加了固定 BC 的噪聲碰拍，但沒有保住三個 seed 原有的確定性接觸能力。** 新 PPO 最後與重載為1/5、2/5、2/5，仍低於BC的3/5、4/5、3/5。唯一合法回球出現在固定 BC 噪聲診斷；PPO 訓練及全部均值評測仍無合法回球。沒有以總 reward 或相對舊 PPO 的改善替代接觸保留。

| seed | BC初始 | 原.3 PPO最後 | 新.1 PPO最後／重載 | 原BC成功球仍接住 | noise碰拍 .3→.1 | 新noise合法 |
| --- | --- | --- | --- | --- | --- | --- |
| 7101 | 3/5 | 1/5 | 1/5 | 0/3 | 6→16 /50 | 0/50 |
| 7102 | 4/5 | 0/5 | 2/5 | 2/4 | 7→11 /50 | 1/50 |
| 7103 | 3/5 | 1/5 | 2/5 | 1/3 | 8→9 /50 | 0/50 |

7101最後碰到的10818原本是BC漏接球；它原有的9378、5255、12250三球全部失去接觸。7102保留10818／5255，失去9378／12250；7103保留5255、增加9378，失去10818／12250。因此只比較總數仍會高估「保住原能力」。

### 8.1 固定 BC 的150回合配對噪聲結果

| seed | raw ID | 碰拍 .3→.1 | 新合法 | 新.1全部終局（每格10） |
| --- | --- | --- | --- | --- |
| 7101 | 9378 | 0→2 /10 | 0 | arm_fault 3、miss 2、unexpected_contact 3、wrong_bounce 2 |
| 7101 | 10818 | 2→3 /10 | 0 | miss 6、out 2、unexpected_contact 2 |
| 7101 | 5255 | 3→4 /10 | 0 | out 6、unexpected_contact 1、wrong_bounce 3 |
| 7101 | 12250 | 0→4 /10 | 0 | miss 6、out 1、wrong_bounce 3 |
| 7101 | 14852 | 1→3 /10 | 0 | miss 7、out 2、wrong_bounce 1 |
| 7102 | 9378 | 1→3 /10 | 0 | miss 4、out 1、unexpected_contact 3、wrong_bounce 2 |
| 7102 | 10818 | 3→2 /10 | 0 | miss 8、wrong_bounce 2 |
| 7102 | 5255 | 1→2 /10 | 0 | out 6、unexpected_contact 2、wrong_bounce 2 |
| 7102 | 12250 | 1→2 /10 | 1 | legal_return 1、miss 8、wrong_bounce 1 |
| 7102 | 14852 | 1→2 /10 | 0 | miss 8、out 2 |
| 7103 | 9378 | 1→0 /10 | 0 | arm_fault 3、miss 2、unexpected_contact 5 |
| 7103 | 10818 | 3→3 /10 | 0 | miss 6、out 2、unexpected_contact 1、wrong_bounce 1 |
| 7103 | 5255 | 0→3 /10 | 0 | out 8、unexpected_contact 1、wrong_bounce 1 |
| 7103 | 12250 | 2→1 /10 | 0 | miss 9、wrong_bounce 1 |
| 7103 | 14852 | 2→2 /10 | 0 | miss 8、out 1、wrong_bounce 1 |

配對的舊漏接→新碰拍／舊碰拍→新漏接依序為13／3、8／4、6／5；只有標準常態來源配對，閉環觀測及回合長度並不相同。7103僅多一次碰拍，不能以總計36/150對21/150掩蓋其改善很小。每個模型全部參數在runtime逐tensor核對不變；舊與新模型檔hash一致。保存了配對key和結果，沒有保存每tick draw或前後完整tensor快照；不能冒稱獨立逐draw重播。

**合法正例：seed7102、raw12250、repetition0**。終局`legal_return`、`net_touched=false`，落點約`[0.141487, 0.331467] m`，duration1.08333s，實際reward約`+1 +5 −0.00011912 =5.999881`。`target_success=false`只是未落中央目標，按本輪「對方任意半桌」規則仍是成功。它是已記錄的隨機策略正例，未額外重播、未選成模型或訓練示範，也不代表確定性／泛化能力。

### 8.2 固定最後 PPO 的逐球結果

| seed | raw ID | BC hit | 原.3 PPO hit | 新.1 PPO hit | 新.1終局（重載相同） | 合法 |
| --- | --- | --- | --- | --- | --- | --- |
| 7101 | 9378 | 是 | 是 | 否 | miss | 0 |
| 7101 | 10818 | 否 | 否 | 是 | wrong_bounce | 0 |
| 7101 | 5255 | 是 | 否 | 否 | out | 0 |
| 7101 | 12250 | 是 | 否 | 否 | miss | 0 |
| 7101 | 14852 | 否 | 否 | 否 | miss | 0 |
| 7102 | 9378 | 是 | 否 | 否 | miss | 0 |
| 7102 | 10818 | 是 | 否 | 是 | out | 0 |
| 7102 | 5255 | 是 | 否 | 是 | wrong_bounce | 0 |
| 7102 | 12250 | 是 | 否 | 否 | miss | 0 |
| 7102 | 14852 | 否 | 否 | 否 | miss | 0 |
| 7103 | 9378 | 否 | 否 | 是 | wrong_bounce | 0 |
| 7103 | 10818 | 是 | 否 | 否 | miss | 0 |
| 7103 | 5255 | 是 | 是 | 是 | wrong_bounce | 0 |
| 7103 | 12250 | 是 | 否 | 否 | miss | 0 |
| 7103 | 14852 | 否 | 否 | 否 | miss | 0 |

初始／最後／重載各三seed×五球＝45個完整計分評測；原runner另做5球零動作基線，與150噪聲及訓練分母分開。初始15球逐球重現歷史BC，最後與重載15球的hit／outcome／net／target全部相同。均值評測沒有合法落點，落點一致性分支無樣本，不能把空分支當成已驗落點重現。

### 8.3 訓練覆蓋與完成回合

| seed | 原.3完成回合hit | 新.1完成回合hit | 新全rollout接觸事件 | 新arm_fault | 新合法事件 | 有資料的未完成尾段 |
| --- | --- | --- | --- | --- | --- | --- |
| 7101 | 13/109 | 17/110 | 18 | 1 | 0 | 16 |
| 7102 | 6/112 | 24/113 | 26 | 5 | 0 | 14 |
| 7103 | 23/111 | 18/110 | 20 | 6 | 0 | 16 |

完成回合共333個、59碰拍、0合法；全部18,432 transitions有64次接觸、0合法，差的5次接觸在46個未完成尾段內，全部保留。7103訓練碰拍由23/111降至18/110，不能說每個seed的訓練覆蓋都增加。舊完整rollout未保存，只可比較完成回合，不能把舊42與新64當同一分母。

| seed | raw ID | 完成回合 | 碰拍 | 合法 | 全部訓練終局 |
| --- | --- | --- | --- | --- | --- |
| 7101 | 9378 | 22 | 0 | 0 | arm_fault 1、miss 16、unexpected_contact 5 |
| 7101 | 10818 | 23 | 9 | 0 | miss 14、out 6、wrong_bounce 3 |
| 7101 | 5255 | 22 | 5 | 0 | out 16、unexpected_contact 1、wrong_bounce 5 |
| 7101 | 12250 | 22 | 1 | 0 | miss 20、unexpected_contact 1、wrong_bounce 1 |
| 7101 | 14852 | 21 | 2 | 0 | miss 19、out 1、wrong_bounce 1 |
| 7102 | 9378 | 23 | 0 | 0 | arm_fault 5、miss 9、unexpected_contact 9 |
| 7102 | 10818 | 22 | 5 | 0 | miss 17、out 5 |
| 7102 | 5255 | 19 | 9 | 0 | illegal_hit 1、out 11、unexpected_contact 1、wrong_bounce 6 |
| 7102 | 12250 | 26 | 3 | 0 | miss 23、wrong_bounce 3 |
| 7102 | 14852 | 23 | 7 | 0 | miss 16、out 5、wrong_bounce 2 |
| 7103 | 9378 | 19 | 0 | 0 | arm_fault 5、miss 5、unexpected_contact 9 |
| 7103 | 10818 | 22 | 0 | 0 | miss 22 |
| 7103 | 5255 | 24 | 7 | 0 | arm_fault 1、out 13、unexpected_contact 3、wrong_bounce 7 |
| 7103 | 12250 | 21 | 2 | 0 | miss 19、wrong_bounce 2 |
| 7103 | 14852 | 24 | 9 | 0 | miss 15、out 7、wrong_bounce 2 |

### 8.4 實際獎勵收支與 advantage

以下是**完成整回合**分項總和；各組合法分都是0，沒有把A不領取的guidance診斷加進reward。

| seed | 回合組 | 數量 | contact | legal | action_rate | fault | 總回報 | 每回合平均 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7101 | 有碰拍 | 17 | 17 | 0 | -0.00185405 | 0 | 16.99814624 | 0.99989096 |
| 7101 | 無碰拍 | 93 | 0 | 0 | -0.01047063 | -1 | -1.01047061 | -0.01086528 |
| 7102 | 有碰拍 | 24 | 24 | 0 | -0.00275272 | 0 | 23.99724746 | 0.99988531 |
| 7102 | 無碰拍 | 89 | 0 | 0 | -0.00986857 | -5 | -5.00986853 | -0.05629066 |
| 7103 | 有碰拍 | 18 | 18 | 0 | -0.00216359 | 0 | 17.99783617 | 0.99987979 |
| 7103 | 無碰拍 | 92 | 0 | 0 | -0.01057870 | -6 | -6.01057881 | -0.06533238 |

全部完成回合為`+59 contact +0 legal −12 fault −0.03768826 action_rate ≈46.96231191`。有碰拍平均回報約+.999885，沒有有碰拍的arm_fault回合；原.3對應平均約+.998976。兩組都不支持「動作成本抵消碰拍分」或「接觸事件直接收到負分」。`illegal_hit`仍可在先前有效接觸後發生，所以該回合可hit=true，終局仍是失敗。

下表是**接觸發生單步**的更新前統計，包含未完成尾段；值與return是critic／GAE目標，不是整回合未折扣總回報。

| seed | 接觸步數 | value均值 | return均值 | raw GAE均值 | normalized advantage均值 | 兩種advantage為正比例 |
| --- | --- | --- | --- | --- | --- | --- |
| 7101 | 18 | 0.006901 | 1.000465 | 0.993564 | 7.199978 | 100% |
| 7102 | 26 | 0.031753 | 0.989833 | 0.958080 | 5.927171 | 100% |
| 7103 | 20 | 0.027882 | 0.966870 | 0.938988 | 6.581390 | 100% |

64/64接觸事件的raw GAE與normalized advantage均為正，因此資料不支持「接觸當步因advantage變負而被懲罰」。但準備動作的訊號不是全正：把每個已完成hit回合從reset至首次接觸（包含接觸步）合併，normalized advantage為正的比例分別為53.79%、55.14%、59.31%，對應686／905／693個transition。這是步數加權的事後分組，不是每回合成功率，也不是負advantage一定錯誤的證明；不能從相同回合的末端獎勵推定所有準備步應有相同符號。

**首輪更新是具體待查線索。** 三seed首輪各384 transitions／每env .5s，contact、legal、fault、done全部0；實際只有約−.000849／−.000788／−.000858的整rollout動作成本。未預熱critic的value均值為−.140046／−.135422／+.023296；raw GAE均值卻為+.033857／+.055886／−.006473，normalized advantage仍提供相對排序。首輪後KL已達.024477／.032543／.019794。數值已獨立反向重算，說明在尚無接觸事件的rollout，value差與bootstrap已形成更新訊號，原entropy項也仍作用。這不是接觸獎勵給錯號的證據，也尚未證明第一輪就是之後能力流失的原因。

舊.3沒有保存逐步value／GAE，**不可還原**與新組的完整advantage差異。本輪沒有改reward／gamma／lambda／Critic初始化，因而沒有隔離獎勵稀疏性、時間信用分配、critic偏差及策略更新各自的因果效果。沒有合法訓練事件也表示本次PPO從未收到+5合法回球訊號；固定BC噪聲中的一次合法沒有拿去更新模型。

### 8.5 小 std 並沒有令更新更穩

| seed | 平均KL .3→.1 | 新最大KL | PPO ratio裁切 .3→.1 | raw action越界 .3→.1 | 新最後六軸std範圍 | 新最後entropy |
| --- | --- | --- | --- | --- | --- | --- |
| 7101 | 0.01985→0.02840 | 0.03911 | 26.82→33.01% | 32.59→10.11% | 0.099326–0.100490 | -5.304005 |
| 7102 | 0.02135→0.02914 | 0.04672 | 25.65→32.19% | 23.91→5.08% | 0.099824–0.100855 | -5.288759 |
| 7103 | 0.01748→0.03021 | 0.05498 | 24.19→34.77% | 17.35→5.65% | 0.099295–0.100570 | -5.299987 |

表內平均每輪等權、共16輪。PPO ratio裁切與action超出[−1,1]是兩種不同指標；六維Gaussian differential entropy可為負。完整六軸std與逐輪數值保存在learning.jsonl。std有更新但維持約.1，沒有std爆炸；動作越界減少，同時三seed的平均KL及PPO裁切比例都增加，不能把噪聲較小等同更穩定。沿用原adaptive lr／desired-KL機制，沒有加KL停訓或臨時降lr救結果。

| seed | 平均tracking RMSE（mrad）.3→.1 | 平均request-applied gap（rad）.3→.1 |
| --- | --- | --- |
| 7101 | 0.7759→0.7656 | 0.19516→0.10879 |
| 7102 | 0.8058→0.7981 | 0.20656→0.10618 |
| 7103 | 0.7926→0.8000 | 0.21862→0.13104 |

### 8.6 驗證、成本與交接

35項相關CPU預檢PASS；其後以僅記憶體內canonical PACE來源路徑的launcher，補驗完整相鄰38項CPU測試PASS，0skip/error/failure。兩者重疊，不相加成73項。先前兩次較廣CPU嘗試的symlink來源識別／固定mean hash失敗保留；曾嘗試的predictor檔案修改已完全撤回，最後只有CPU launcher在記憶體將SOURCE.resolve()指向同一固定來源，沒有放寬任何byte/hash檢查。這不宣稱未調整的E runtime可直接在此共享symlink工作樹啟動。

GPU noise與PPO各只有一次有效完整執行，均exit0。獨立CPU核算PASS／exit0，驗184份輸入hash、三seed所有初始Actor／Critic／std張量、每個Adam參數320步、16×24×16預算、所有配對與重載分類、reward收支和GAE。最大return誤差2.31e−7、normalized GAE誤差1.37e−6、單步分項加總誤差5.76e−8。全部timeout_count為0；沒有獨立保存terminal critic輸入，故有timeout時的terminal value一般性重建不在本次證據內。正常運動的state-write增量只等於自動reset批次，既有直接寫入仍限reset。

成功noise應用內485.63s／含launcher 502.87s；PPO應用內466.32s／含launcher 531.47s。另有三次0計分啟動失敗，合計25.73s。GPU曾與另一研究共用，這些是程序wall time，不是利用率積分或公平吞吐比較。

事前協定與原始資料在主工作區本地`.agents/runs/foundation/m7/initial_std/`：`protocol.json`、`source.patch`、`historical_source/`、`noise.json`、`ppo/A_<seed>/{initial.pt,policy.pt,result.json,learning.jsonl,rollouts.pt}`、`verification.json`、`analysis.json`及各execution receipt。protocol SHA-256為`d1ab8506202c0f90d1d772a1de694db3b772f8c017e22e97126a9fee6b033683`。模型、原始rollout及失敗證據不入Git。沒有新增圖、影片、完整套件重跑或額外物理重播。

實作保留在`/home/dsa-cli/.codex/worktrees/bc-ppo-initial-std/airbot_tt`，主線另一R實驗的程式正在獨立演進，未將兩方runner混合。主工作區只同步本研究筆記、索引、ROADMAP與唯一PLAN，保留其他未提交內容。未commit／push、未操作真機、未延長預算；本工作包完成並停止。

**唯一推薦的下一工作包：檢查 reward／advantage／PPO 更新造成的 BC 能力流失。** 本輪已證明固定BC較小噪聲增加碰拍，而更新後仍退步；應以已保存的首輪無事件bootstrap與後續準備步訊號、KL及逐球能力流失為起點，隔離更新如何改變既有接觸能力。這是下一包的研究方向，不是本輪已證實根因，也不在本輪追加訓練或同時修改多個參數。
