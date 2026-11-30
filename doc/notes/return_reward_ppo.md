# 合法回到整個對方半桌：獎勵設計與R實作

**最新狀態（2026-11-30，Asia/Shanghai）：使用者已暫停長程Goal，無本任務訓練在跑，能力未達標。** 窄題目低噪聲三seed32/32只算配方診斷；101顆不同來球上，原BC三seed合法全0/101，同一套固定動作1/101。合法示範BC和250ms接管亦失敗，詳見本文末節。以下按時間保留各候選的當時結果，不把歷史「下一步」當成仍在執行。

2026-11-30（Asia/Shanghai）更新：五顆DeepMind球的第一批R已完成，三seed最後皆只碰拍1/5、合法全0，**工程PASS、配方效用FAIL**。獨立合成候選`half-table-return-synthetic-v1`亦完成：7101最後及重載仍32/32合法，7102由3/32升至32/32，7103卻由32/32降至5/32。這是已讀窄分布的實際改善與退化，**工程PASS，跨seed穩定性FAIL**；沒有解決五球或M8三目標驗收。設計與生產資料流見[本篇後節](#2026-11-30r實作與第一批訓練)，完整結果與下一個待確認問題見[合成研究](#2026-11-30合成候選三seed完成改善與退化並存)。

以下保留2026-11-25的設計依據與當時狀態；其中「未實作／未授權訓練」及短候選限制是歷史記錄。本次長程授權已允許本地實作、訓練和依證據迭代，單批結束不代表總目標完成。

2026-11-25（America/New_York）。基線為乾淨的`main / 8b76dd7`；個人／團隊同步狀態沿用本次交接。本篇交付**尚未落地的獨立研究變體**，不是修改原A–E，也不是宣告新配方已學會回球。推薦先用「實際合法+5、有效離拍品質最多+1、安全／非法終止−2」，配較長折扣、較小固定探索、Critic預熱及柔性的BC保留。先不加獨立碰拍分或新的apex接近分。

本輪核對現行程式、固定PACE原檔及既有結果，只做106份保存離拍狀態的CPU離線計算；新增PhysX回合、BC／PPO／predictor更新均為0。候選公式的計算完成不等於學習效用PASS。

## 先拆任務，再決定需要什麼訊號

目標是正常reset後，用自主六關節動作，把球合法送到**對方任意半桌位置**。沿用`rally_net_contact_v2`：己方反彈後有效拍面接觸，依現有跨網／實際桌接觸狀態機判合法；擦網本身不是失敗。它仍不是完整ITTF規則或所有繞網情形。

拍面位置、方向、接觸時刻與局部速度共同產生出球狀態。不需要分別指定唯一拍速、朝向、apex或中央落點。學習需要回答三件事：有沒有取得可用接觸、離拍球路比其他失敗好在哪、最後是否真的合法。第三件由實際事件確認，第二件用有界的物理引導；只要第二件對接觸提供足夠正訊號，第一件不必另發一份常數獎金。

「足夠」在此指已有訊號覆蓋任務、失敗附近有排序、合法單回合的主分數占優勢，且配方能把後果傳回擊球前。它不代表獎勵已保證PPO收斂，也不代表原五球已證實存在合法解。

## 已知問題、證據與尚未證實的解釋

| 已核對的事實 | 能支持的判斷／界線 |
| --- | --- |
| 候選2 BC三seed自主及重載碰拍3/5、4/5、3/5；PPO後1/5、0/5、1/5，全部0合法 | 原短配方未保住已有接觸，不能把BC稱為回球技能；不能據此斷言PPO無效 |
| std=.3配對噪聲下BC只有6/50、7/50、8/50碰拍；原initial全0 | 原探索容易破壞接觸是有根據的線索；較小std能否改善學習尚未隔離 |
| 332訓練回合：42碰拍、0合法、20 arm_fault、22 unexpected_contact；平滑成本合計約−.3263、平均−.00098 | 不支持「平滑項壓倒碰拍」；現行A只對arm_fault給−1，unexpected_contact等終局不另扣事件分 |
| A為首次有效碰拍+1、實際合法+5；沒有出球品質 | 多數碰拍失敗只拿同一份+1；它沒有指定該往哪種出球改善 |
| 原C的`return_teacher`要求向前、網事件及對方landing；預測遇網／部分桌邊即停止 | 大片失敗球會同為0；數值／模型無效與明確失敗混在同一valid出口，難提供失敗附近排序 |
| 本機gamma=lambda≈.9479718；24步=.5s。BC保存的10次自主碰拍在.5396–.9437s，前三seed首次rollout均0完成回合 | 首批更新早於這些確定性碰拍；短rollout依賴尚未學好的Critic，並非完全收不到未來訊號。隨機rollout不能直接等同上述確定性軌跡 |
| 既有combined不同合成分布的50次合法回球，離拍至終局約.6281–.8427s | 結果還會延遲約30–40個策略步；不是原五球的合法飛行時間證明 |
| 原adaptive更新器的lr可在1e−5至1e−2間變動；BC短PPO逐輪記錄lr最大1e−5／1e−5／2.25e−5，整批KL最大.03161／.03681／.03318 | 初始lr不等於上限；KL調lr不是early stop。逐輪末lr也不是每個minibatch的完整軌跡 |
| BC短PPO第一輪raw action限幅比例約12.24%／10.42%／12.37% | BC與原std搭配時不能沿用「從零PPO幾乎不裁切」的描述；限幅的因果占比尚未隔離 |

尚未證實的假設包括：較長折扣能改善合法回球、低噪聲保留接觸而仍有足夠擊球探索、Critic早期誤差促成了退化、柔性BC約束能保留有用動作而不鎖死錯誤回球。它們都需要後續有界實驗，不能包裝成已找到唯一根因。

## 對照原PACE：沿用方法思想，保留可比較基線

核對的官方來源是`fdb192f8fff9f5ca54c4ec4a8441fda5174ca078`，本輪選讀的reward、T1配置、TT PPO配置、PPO、Storage、ActorCritic六檔SHA與`configs/pace_sources.json`相符。原版完整訓練仍NOT_RUN；原公式及時序詳見[獎勵筆記](pace_rewards.md)與[資料流](pace_pipeline.md)。

原PACE有50Hz、gamma/lambda=.95、24步、5 epochs×4 minibatches、adaptive lr起始.001、entropy .006、Gaussian std初始1。`PPO`類別的gamma預設.998不是桌球任務實際配置；不能混讀。本機把原桌球折扣轉成48Hz的`.95^(50/48)`，這個換算本身沒有算錯。

PACE的reaching是`exp(−max(d,.15)/.25)`；contact是幾何接近代理；landing偏好(1.15,0)，net偏好1.11m。RewardManager乘.02後，contact最多3、landing為`1.2*(3−d)`、net最多2，success區域項每啟用步約2，且原success函數沒有嚴格首次事件latch。本機C保留公式形狀與來源事件尺度、中央目標改為(.75,0)，另用實際離拍及較嚴格的預測有效域；A則是另一套稀疏適配。不能把A的失敗解釋成已證明原PACE完整引導無效。

推薦設計保留「物理預測提前評估出球」的思想，改成整半桌與失敗鄰域的任務變體。原A–E、原來源檔及所有負結果保留；新變體應另命名，例如`half-table-return-v1`，不得把舊結果重新標成新配方。

## 推薦獎勵：兩個正向事件已足夠作第一個候選

每個48Hz策略步：

\[
r_t=5I_t^{\rm legal}+I_t^{\rm release}Q(s_{\rm release})
      -2I_t^{\rm unsafe}-10^{-3}\Delta t\lVert a_t-a_{t-1}\rVert_2^2,
\qquad \Delta t=1/48.
\]

`a`是原六維raw Gaussian action；保留既有action-rate成本及真實驅動／限幅接口。這個成本按時間積分，三種事件分不再乘dt。raw Gaussian無界，成本也無全域上界；後面的分數排序是同等安全／相近成本下的事件分排序，不冒稱任何任意raw action都受同一總分界限保證。

| 項目 | 觸發時機與一次性語意 | 分數 |
| --- | --- | --- |
| 實際合法 | 真實狀態機首次進入legal_return、reset之前 | +5 |
| 離拍品質 | 首次有效拍面接觸已結束、相對拍面向外分離，沿原release latch最多一次 | `Q∈[0,1]` |
| 安全／非法 | arm_fault、unexpected_contact或illegal_hit的首次終止，三者互斥 | −2 |
| 普通失敗 | miss、out、wrong_bounce | 不另加終局常數，已發離拍分保留 |
| 數值／模型不支援 | 無可信離拍狀態、積分失敗或超出下面的域 | 品質0並記原因；實際合法分照常有效 |

不加獨立contact分：有限、支援域內的離拍品質為正，已提供「碰到並離拍」的誘因；再加常數只增加任意回球的吸引力。接觸仍單獨統計。接觸尚未分離時不先發分；50ms latch等待超時、非法接觸或reset不發品質。它不獎勵黏球、反覆觸碰或停留時間。若後續證據顯示大量有效接觸因模型不支援完全沒有品質，先處理該明確缺口，不預先加第三份正獎勵。

−2是新變體的候選尺度，取代目前僅arm_fault的−1：品質最多1，若unsafe在其後2s內到來，採下面gamma時，最壞事件淨值也小於`1−2*.8252<0`。先領品質再碰手臂不能靠折扣把這條失敗變成正收益。既有安全停止仍立即生效，不用負分代替保護。

### 品質公式：整半桌距離＋過網不足，沒有中央目標

世界／env局部座標沿現有定義：對方為+x、網在x=0。對方桌面水平集合為

\[
\mathcal S=[0,1.37]\times[-.7625,.7625]\quad({\rm m}).
\]

從量測離拍球心／速度出發，用**同一重力與3D二次阻力**積分自由飛行，求首次下降穿過球心接觸高度`z_L=.76+.02=.78m`的時刻`t_L`與水平點`p_L`。這是為失敗球也能算距離而延伸的**無網碰撞、無桌面反彈的假想飛行**；`p_L`不是保證會發生的實際落點。積分到2s，尚未下降到該平面則標不支援，不補造點。

設`d_S=dist(p_L,S)`，可直接計算：`dx=max(0,−x_L,x_L−1.37)`、`dy=max(0,abs(y_L)−.7625)`、`d_S=hypot(dx,dy)`。整個集合內都取0，桌邊不硬切為invalid；桌外距離連續增加。主成功事件仍由PhysX確認，邊緣接觸不因這個幾何近似改判。

若在`t_L`之前有向前穿越x=0，計算球心過網高度`z_N`及不足量`h=max(0,.9325−z_N)`，其中`.9325=.76+.1525+.02`。若完全沒有這次穿越，定義`h=.1525m`，表示本次尚缺過網，而不是假造一個量測／預測網高。這個值在「恰好到網下方接觸平面」的極限與上式一致；短球、回己方及反向球仍由`d_S`進一步排序，不全部變成0。

現行狀態機也會把跨網時`abs(y_N)>.7625m`判out，因此同次穿越另取`d_N=max(0,abs(y_N)−.7625)`；沒有穿越時取0，由前述短球不足量處理。這只補現有回球規則，不擴到繞網任務，且重用同一30cm尺度。

\[
D={d_S+d_N\over .30\ {\rm m}}+{h\over .10\ {\rm m}},\qquad
Q={1\over1+D}.
\]

30cm桌外誤差或10cm網高不足各對應一單位缺陷；只有其中一項時品質為.5。這是可解釋的起始尺度，未做參數搜尋。正常離拍域限定有限狀態、網前x<0及z>.78；擴到其他情況須另訂語意。沒有穿越、撞網傾向或桌外是**可計算的失敗**，不是積分invalid。

| 假想球路（算例，非新增PhysX） | 品質Q |
| --- | ---: |
| 半桌內且有足夠網高 | 1 |
| 桌外10cm／30cm，網高足夠 | .75／.50 |
| 假想落半桌內但網高不足5cm | .667 |
| 己方短球20cm，沒有過網 | .313 |
| 己方1m，沒有過網 | .171 |

網頂以上不因更高再加分；半桌內不偏好中央，也不要求多留安全邊界。高拋若仍能及時合法落桌可得到相同品質。網厚、球心在有限碰撞區間的最低高度、擦網改變球速及桌邊動力學未由此簡化公式精確描述；合法擦網可以品質較低、最後仍拿+5。它是引導，不能拿來終止episode或宣稱成功。

### 為什麼用倒數尾部，沒有直接套exp

本輪只讀保存結果內的10份候選2 BC離拍狀態，以及既有combined的96份release record，重用本機`drag_force`與DOP853積分，沒有讀取／更新策略權重或啟動Isaac。

相同缺陷D若用`exp(−D)`，10份BC只有.000694–.012517；其中最小值已接近每回合約.001的平滑成本，早期有效失敗的差異太弱。倒數式為.120880–.185850，保留排序而沒有加contact常數。這是利用既有證據選函數形狀，不是參數網格搜尋；還不能證明PPO能利用這些差異。

其他合成分布96份中，50合法樣本Q=.990702–1；38份out為.121932–.797624；其餘8份為後續fault／非法接觸／wrong_bounce，全數保留。高品質仍可因後續接觸或模型近似失敗，正是保留實際+5與unsafe成本的理由。兩批106份均可算出候選品質，**不是106個新測試回合，也不是原五球出現了50次合法**。BC記錄的分離使用幾何表面點速估計，與生產latch的TCP速度不完全相同；本輪只評狀態上的公式，沒有驗證新觸發時序。

本地生成入口為`.agents/runs/foundation/m7/reward_design/reward_inspection.py`，輸出同目錄`inspection.json`；綁定四份既有報告、球參數、力律及腳本SHA，固定Isaac映像的CPU Python執行exit0，無GPU／新物理互動。初次腳本命名`inspect.py`遮蔽標準庫、在numpy匯入階段exit1；改名後完成，未安裝依賴或變更上游。正式檔重用穩定檔名，沒有新增圖／影片。

## PPO配方：時間、探索、Critic與技能保留一起自洽

下表是一套推薦起始配方，並非各數值已經找出最優。原配方仍保留，尚未實作或授權訓練。

| 設定 | 推薦值與理由 |
| --- | --- |
| 物理／動作／觀測 | 維持960Hz／48Hz、原六維±.6rad residual、115維Actor／200維Critic、原限速／限加速度與raw action log-prob契約 |
| Actor起點 | 每seed對應的已驗候選2 BC；不用失敗後PPO或挑最好seed |
| gamma | .998，1s後保留.9084、2s後.8251；與擊球前準備及離拍後飛行的時間相稱 |
| lambda | .98，與gamma獨立配置；每秒GAE直接殘差權重約.3444，接受較高方差以減少早期對不可靠Critic的依賴 |
| rollout | 每env96步=2s、16env共1536 transitions；減少首批完全沒有接觸與終局的風險。邊界仍需bootstrap，96步不保證每個跨邊界episode完整 |
| 探索 | 每joint固定raw std=.10，等效未限幅位置目標噪聲.06rad；原.3為.18rad。仍每步抽樣，不改成確定性訓練或額外相關噪聲 |
| entropy | 0；std固定時entropy不提供可調探索，沒有理由再讓它推高std。std須真正凍結／排除optimizer，不能只改init_std然後照常學 |
| PPO更新 | 2 epochs×4 minibatches，每批384；clip=.2、max_grad_norm=1、value係數1、全rollout advantage normalization，保留現行網路及尺度 |
| lr／KL | 正式PPO固定lr=1e−5，不使用會往上增長的adaptive；每次optimizer step前計全批`KL(old||new)`，>.01不再更新該批；完整更新後>.02則停止這個候選並報偏移過大，不自動降lr重試／挑中途模型 |
| Critic起點 | 新reward下重新預熱原200維Critic，Actor與std不動；不把接觸BC誤當已有價值函數，也不額外向Actor提供真值 |
| BC保留 | 新增下述小權重、只在碰拍前的均值錨定；不是永久精確模仿腳本，沒有新增示範或BC重訓 |

原gamma下，1s後直接獎勵只剩.07694，而GAE殘差的直接路徑`(gamma*lambda)^48`更只有.00592；新配方分別為.90838與.34444。gamma決定折扣目標，lambda決定估計的bias／variance，不能相互代替；Critic已準確時，lambda較小也可能足夠。本推薦沒有把lambda直接設成gamma，亦未宣稱長rollout能取代Critic。

只比較事件分、且合法終局在2s內：失敗品質至多1，合法主分即使從reset折扣仍至少`5*.998^96≈4.126`，不需要另加「過網一次」或「靠中央」獎金。這是單回合的尺度檢查。有限加性引導仍可能讓兩個成功率非常接近的策略交換期望分數；它不是保持最優策略不變的potential shaping，更不能取代合法率的主評測。

Critic預熱的最小安排：在凍結BC均值、std=.10的行為下收一次96步×16env；只用完整、真正終止的episode計算新reward下的折扣Monte Carlo return，做10個資料epoch的Critic-only Adam／MSE、lr=1e−4，預熱時不做value clipping。未完成／人工截斷片段不以0偽裝終局。不夠完整樣本就報不足，不自動追加收集。之後清掉預熱storage，以保留預熱權重的fresh PPO optimizer收新on-policy rollout；普通PPO沿用clipped value loss。預熱1536次環境互動必須算進未來事前總預算，不當免費資料；現有記錄沒有保證足夠重建新reward所需的全部critic transition，因此本輪沒有離線假造預熱結果。

### BC保留應該約束到什麼程度

凍結同seed候選2 Actor作參考，在當前rollout的**真實Actor觀測**上計算其均值，不替換觀測，也不把raw ID或未來軌跡餵給Actor。令P為本批碰拍前、未終止的樣本集合：

\[
L_{\rm keep}=0.02\;{1\over |P|}\sum_{o\in P}{1\over6}
 \sum_{j=1}^6\left({\mu_{\theta,j}(o)-\mu_{{\rm BC},j}(o)\over .10}\right)^2.
\]

P為空時此項為0，且獨立記有效樣本數。加在標準PPO總loss上、同一步反傳，不另做PPO後的BC投影。每joint均值移一個探索std對應.02 loss，是可被任務收益克服的小懲罰；分母固定，不讓增大std逃避約束。碰拍後不強迫沿用舊BC延伸動作。

這個anchor只求減少忘掉已有接觸方式，不把BC當最優教師。BC本身全部回球失敗，而接觸前的朝向與速度正是需要修改的部分；即使小權重也可能阻礙新解，所以它是明確假設，不是技能保留保證。第一個短候選固定此係數，不加自動退火、資料聚合或額外teacher；若之後真有「接觸保住但品質不能改善」的證據，才值得隔離這項約束。PPO clip／KL都是相對本批舊策略，沒有這份跨更新的BC參考，不能單靠它們宣稱保住BC。

### timeout與終止不能混用

沿現有契約：真正terminated不補值；人工truncated用reset前terminal critic補`gamma*V`一次，GAE跨reset遮斷；不把`time_outs`再傳上游重補。332個既有完成回合沒有timeout，故不能用這批負結果證明timeout是根因。

若後續把2s明定成「任務期限，之後成功已無價值」，就應另行把該期限視為task termination、加剩餘時間語意並同步SPEC，而不是保留人工截斷bootstrap卻口稱有限時域。這是需要明定的契約，不能在本次設計筆記內偷偷改現有成功／終止規則。

## 對程式資料流的落點與最少還需確認什麼

現行路徑是`PaceEnv.step`→20次`physics_step`→`TensorShotEvents`／`TensorReleaseLatch`→事件差額reward→terminal observation→runner timeout修正→官方Storage／GAE／PPO。新變體只需在release脈衝評一次候選Q、按策略區間領差額，並在同一事件出口領+5／−2；normal reset、部分reset及終局觀測沿現有所有權。原`return_teacher`遇網即停止，**不能直接拿它的valid遮新Q**；需明確新增不含碰撞的離拍品質計算，仍共用球力律／參數，不更改原C的預測器。

gamma／lambda、固定schedule、epochs、rollout長度可用官方PPO原介面表達；固定std、Critic預熱、BC loss及真正的KL停止需本地具名研究擴展。官方`update()`沒有BC loss callback，也沒有KL early stop，不能只填desired_kl就說已有這些行為，亦不能改固定來源檔來繞SHA。本輪沒有寫這些生產實作。

下一步真正有決策價值的確認只有三組，並非重跑全套工程或參數掃描：

1. **品質與事件能否接上。** 106份離線公式覆蓋已完成；落地時只針對新Q的離拍一次性／invalid原因／局部reset，以及一個網下、桌邊、後續碰撞反例做小型針對檢查。舊自由飛行精度PASS不代表新無碰撞surrogate的近網動力學已PASS；不要求它把失敗預測成成功。
2. **固定候選是否有可用學習訊號。** 未來取得訓練授權後，第一份原本就要收的rollout兼作檢查：std=.10下是否仍有接觸／品質差異、Critic MC誤差、mu／sigma／log-prob一致、第一次更新KL與BC偏移。少量單位檢查即可驗std真凍結、warmup不動Actor、anchor不污染觀測。無需先重做300噪聲或重新跑七GPU關卡；所有預熱及診斷互動計入事前預算。
3. **有沒有合法解及短跑收益。** 原五球目前沒有合法回球見證，舊有限IK／規劃搜尋失敗也不是不可達證明。若小預算內品質改善卻始終無合法，下一個問題是取得其中至少一球的動態合法見證或定位物理／動作可行性，不能自動加reward項、加預算或換分布。任一短比較都報全部三seed、各自BC初始／最後contact、legal、fault與品質，固定最後checkpoint；總reward變高不能當成功率提升，也不能從整套配方比較宣稱某單項有因果貢獻。

2026-11-25交付（歷史）：來源與既有證據核對、候選數值重算**PASS（限計算）**；新獎勵接合、Critic預熱、PPO變體與學習效果**NOT_RUN**。SPEC／當時DESIGN的正式執行契約保持原義。該輪沒有新增訓練預算、commit／push或真機操作。

## 2026-11-30：R實作與第一批訓練

這次先把已有依據的整套配方接成可運行候選，開始看真實碰拍、離拍品質及合法回球的變化。沒有先重新跑Foundation、M5或七項舊GPU關卡。第一批為`batch_01`，本地輸出在`.agents/runs/foundation/m7/return_study/batch_01/`；啟動session為31941。首批現已正常完成，結論為工程PASS、效用FAIL，三seed結果與後續決策見本節末段；CPU PASS或產生checkpoint本身不是能力PASS。

### 生產資料流與責任

| 位置 | 實作及其用途 |
| --- | --- |
| [pace_guidance.py](../../src/airbot_tt/pace_guidance.py) | `half_table_quality`以同一重力與`ball.drag_force`積分無碰撞飛行，回傳整半桌距離、跨網側向誤差、網高不足及Q；unsupported有明確原因與空幾何欄位。它不呼叫原`return_teacher`的valid出口。 |
| [pace_env.py](../../src/airbot_tt/pace_env.py) | `PaceEnv(group='R', return_quality=...)`要求顯式配置；共用原物理離拍latch，在脈衝時計一次品質。`episode_return`累計、`step`取前後差額；實際legal／unsafe由原事件機給+5／−2，另保留raw action平滑成本。 |
| [pace_ppo.py](../../src/airbot_tt/pace_ppo.py) | 本地`ReturnPPO`延伸固定版本PPO，加入固定std、BC均值保留和整批KL停止；`complete_episode_returns`與`warmup_critic`處理Critic預熱。上游來源與授權原檔保留。 |
| [pace_bc.py](../../src/airbot_tt/pace_bc.py) | `validate_research_initialization`／`load_research_actor`處理五球候選2；`validate_m74_actor_transfer`／`load_m74_actor`處理合成題目的歷史A。兩者分開核對來源，只轉移Actor，不改舊validator或receipt。 |
| [train_pace.py](../../scripts/train_pace.py) | 同一`train_return`排程預熱、rollout、更新、保存與重載；固定bank使用`evaluate_bank`，合成分布使用既有`evaluate`。配置、來源SHA及選模規則寫入protocol。 |

資料沿`step → 20個physics_step → TensorShotEvents／TensorReleaseLatch → 事件差額reward → terminal observation → timeout補值 → 官方Storage／GAE → ReturnPPO.update`流動。960Hz物理、48Hz策略、六維關節動作、115維Actor與200維Critic保持原接口。Actor沒有取得離拍預測、真值速度或teacher欄位；這些仍只供獎勵、Critic與診斷。離拍紀錄包含量測狀態、時刻、Q及幾何分項；原apex仍可供診斷，但R不領contact或apex獎勵。

### 從已驗BC接到新reward

載入分兩層：先以既有整合驗證綁定的SHA核對候選2、資料、protocol、三seed門檻及原始initial；再按seed建構原ActorCritic，要求所有初始張量包括Critic與std=.3逐值符合舊initial，才載Actor權重。保留原Actor作凍結BC參考後，探索std改為.10。R下的首次確定性五球重播還會逐球比對舊`raw_id／hit／outcome`；這才是本次行為相容檢查，不會改寫舊receipt或弱化舊訓練validator。

Critic預熱收一次96步×16env。`complete_episode_returns`只用由reset開始、真正terminated的完整回合計算折扣Monte Carlo目標；尾段與truncated回合不以0補成完整資料。`warmup_critic`只讓Critic的Adam做10 epochs、每epoch最多4個minibatches、lr=1e−4，前後核對Actor與std完全相同，保存樣本數及MSE。若沒有完整樣本就報錯保留現場，由研究迭代處理；不能假報預熱成功。預熱後重置環境，建立新的PPO optimizer及on-policy rollout。

正式PPO採gamma=.998、lambda=.98、96步rollout、2 epochs×4 minibatches及固定lr=1e−5。std=.10已凍結並排除optimizer，entropy=0；BC參考也無梯度。每個minibatch僅在動作前尚未碰拍的樣本上算標準化均值差，乘.02加入同一步loss，不在更新後投影回BC。更新前先核對保存的mu／sigma／log-prob；每個optimizer step前計算整個rollout的`KL(old||new)`，>.01便結束該批更新，最後>.02便停該候選並保留實際更新後模型。停止候選只是下一輪決策的輸入，不是長程Goal完成。

真正terminated不補值；truncated依reset前terminal Critic補`gamma*V`一次，再傳空`info`給官方Storage，避免上游重補。checkpoint保存policy、optimizer、BC參考、R配置、累積PPO步數、來源SHA及CPU／CUDA RNG；續訓要求配置及程式來源一致，從reset建立新流，沒有保存PhysX現場或承諾逐步完全續接。

### 入口、批次預算與選模

首批重建入口為[configs/pace_return.json](../../configs/pace_return.json)與`--mode pace-return`；該配方已被本批效用結果否決直接延長。以下保留可重跑命令，執行會真正訓練三seed；輸出目錄必須尚未存在，既有batch_01不要重用。新合成候選入口見本篇最後一節：

```bash
./run.sh --mode pace-return --pace-study-config configs/pace_return.json \
  --pace-output .agents/runs/foundation/m7/return_study/new_batch \
  --device cuda:0 --headless \
  --report .agents/runs/foundation/m7/return_study/new_batch.json
```

首批配置每seed最多64次PPO rollout，即98,304 transitions，另計1,536次預熱；三seed合計最多299,520次訓練／預熱互動。每seed設2,700秒，在每批rollout開始前檢查；當前批次和收尾仍可超出這個檢查時點，這不是強制kill的精確時限。來源、固定五個train球、預算與`checkpoint_selection='last'`在開始前寫入protocol。每8次更新作一次五球開發評估，以固定最後checkpoint判斷本批；不從中途結果挑最好模型。45分鐘及64次更新是本批界線，不是整個研究的上限。

每seed收尾另作帶量測的五球評估，從磁碟重載最後checkpoint再評一次，核對逐球`raw_id／hit／outcome`一致。這個重載檢查沒有宣稱完整軌跡逐值相同。`learning.jsonl`保存KL、BC偏移、控制追蹤、品質與訓練完成回合統計；`episodes.jsonl`保存逐回合結果，`development.json`保存開發評估，最終`result.json`及總`results.json`已隨首批完成保存。總wall time包含這些評估；`total_training_transitions`僅計訓練與預熱，不能冒充含評估在內的全部仿真互動數。

首批R的保存後重評由`train_return`依配置呼叫`evaluate_bank`或`evaluate`；當時通用`pace-eval`尚未支援R。其後已在同一入口新增R只讀重評，支援顯式`--pace-study-config`評估JSON，實際配對結果與命令見[下節](#2026-11-30固定模型配對確認均值與採樣的落差)。合成分支不產生bank evaluator的物理子步motion capture，兩者都保存逐回合分類及合法落點。來源擴展另記historical-to-current映射，不改舊receipt來裝成相容。

### 工程檢查與評測統計的邊界

固定Isaac映像內的定向CPU檢查已PASS：涵蓋解析拋體、整半桌／網下／桌邊／反向球品質、離拍與事件計分，固定std／Critic-only／BC錨定／KL停止，以及歷史Actor的三seed來源轉移。合計32項（環境與獎勵16、PPO4、來源轉移及相關回歸12）；這些只確認修改接口與算法行為，沒有用測試數代替能力證據。沒有重做整輪物理驗收，第一批實際rollout同時回答接觸覆蓋、品質差異與學習偏移。

`training_hit_rate／training_legal_rate`的分母只有**已完成的訓練回合**。週期開發評估會在rollout邊界重置環境，當時未完的回合已提供訓練transition，但不進這個完成回合分母。因此它們是學習診斷，不能當完整來球驗收率。每次五球開發評估仍固定計五個原始案例，各自的miss／fault／out完整保留；16env中的padding及後續reset回合不計入五球分母。

五球已用於訓練及選擇研究方向，不是validation或最終測試。Q使用無碰撞近似，擦網與桌邊可能使高Q仍失敗；實際合法率必須分開報。這套配方同時改獎勵、折扣、探索與更新，結果不能歸因單一因素。首批完整結果已用於否決直接延長、轉向版本化課程；原五球負結果保留，最終M8分布與門檻不縮小。沒有commit／push、真機或發布。

### 2026-11-30：有限拍面與動態路徑搜尋，尚無合法見證

這次有界CPU搜尋確認：放開拍面接觸位置、六軸擊球速度及加速度，能找到比原接觸腳本更向前、向上的出球；但仍未找到預測可清網落在對方半桌的候選。三個成功程序共26次局部優化，22條路徑通過完整關節命令預檢，**0條預測清網回球**。這裡的接受只表示命令可執行，不表示實際碰拍或合法；沒有據此新增GPU重播，也沒有把有限搜尋失敗稱為物理不可行。

原回球搜尋指定中央落點所需的拍面法向，再要求球碰TCP中心，可能漏掉同一拍面偏心接觸的解。這次直接重用既有`workspace/samples.npz`的4097個碰撞檢查通過姿態及426個拍面點，與保存來球預測對位，沒有重建工作空間或重跑舊IK網格。先選已有向前出球線索的12250，以及保存姿態中可有向上法向的9378；最後依當時R7102訓練的5255離拍Q≈.5305、碰網後wrong_bounce，追加該時刻附近兩個既有姿態種子。這是開發線索，不是三seed最終結果。

資料流集中於[deepmind_audit.py](../../tests/deepmind_audit.py)的`forward_witness_search`：讀既存URDF與TCP變換（不呼叫會重寫資產的`racket_model`）→預測反彈後來球→由球心在當前拍面座標的投影約束有限接觸面→算接觸點Jacobian與出球→用同一球力律、整半桌品質排序→檢查全路徑與原`PositionCommand`。接觸點速度包含`v_TCP + omega × offset`，法向速度為`u_n`時，理想出球為`v_out = v_in + (1+e)(u_n−v_in·n)n`；不預先指定法向或中央落點。拍面內縮3mm、落點內縮4cm與網高額外2cm只用於搜尋裕量，不改R獎勵或真實成功規則。

三次搜尋依序解除有證據的候選家族限制：最小範數qdot會迫使某些關節反向運動而受加速度限制，因此第二次直接優化qdot六分量；第二次仍不足，第三次再放開原兩段五次曲線固定為0的擊球加速度qdd六分量，維持C2連續及解析位置／速度／加速度極值檢查。準備及收拍仍受原±.6rad、1.5rad/s、8rad/s²與碰撞規則限制，生產`trajectory.py`未改。每球至多四個有依據的種子，追加5255只有兩個；每個局部求解至多160次迭代，沒有擴成全分布搜尋。

| 候選家族 | 局部優化／完整命令接受 | 12250最佳理想Q | 無碰撞預測結果 |
| --- | ---: | ---: | --- |
| 最小範數qdot | 8／4 | .2923 | 落在網前26.9cm |
| 自由qdot六軸 | 8／8 | .3814 | 落在網前2.9cm |
| 自由qdot與qdd六軸 | 10／10 | .4802 | 落點已在對方，但過網球心高.8242m，低於.9325m清網線10.8cm |

原`action_preflight`在指定時刻驗姿態，並不證明理想擊球速度已由48Hz命令實現。因此另外只讀保存actions，經原`PositionCommand`的960Hz子步重算q／qd，再以真正的**命令狀態**重算接觸點速度與Q。最後12250兩個不同候選為Q=.4753／.4780，網高.8221／.8233m，仍未清網；9378與5255仍落在己方。命令狀態仍不是PhysX實際狀態，尚未驗證球與手臂遮擋、首次實際接觸位置及碰撞後球速。5255搜尋Q≈.284甚至低於已觀察到的PPO離拍品質，更說明這個有限曲線家族不能作全域不可行證明。

本地證據集中於`.agents/runs/foundation/deepmind_audit/forward_witness/`：首輪`search.json`、`joint_velocity/search.json`及`joint_acceleration_fixed/search.json`保留全部解與拒絕，後兩者各有`command_dynamics.json`；`verification.json`核對來源、分母與成本。三個成功CPU搜尋程序均exit0，合計wall time **266.27s**。自由qdd首啟動因NumPy多項式求值誤傳list而exit1，修為ndarray後完成；失敗wall time未量測，沒有補造。原protocol／receipt及每次修改的精確patch保留，v1／v2漏列的品質函式SHA另與仍凍結的訓練protocol核對，沒有回寫舊receipt。既有16個審查函式AST不變，語法與diff檢查PASS；這些PASS限CPU執行與命令預檢，PhysX見證為NOT_RUN。

現行入口執行最後的自由qdot／qdd家族。在既有含NumPy、SciPy、Torch的CPU Python環境執行；本次使用固定Isaac映像且未配置GPU。重跑會產生新的搜尋成本，須指定尚未存在的輸出目錄；不覆寫上述證據：

```bash
PYTHONPATH=src:tests python tests/deepmind_audit.py --stage forward-witness \
  --output .agents/runs/foundation/deepmind_audit/forward_witness/new_search \
  --maximum-seconds 1050
```

此搜尋已收斂，沒有為明知低網的近似重複解建立新的GPU測試框架。搜尋完成當時三seed訓練尚未結束；其後的完整結果與課程決策見下節。搜尋或單批訓練完成均不代表長程能力目標完成。

### 2026-11-30：首批三seed完成，配方效用FAIL

`batch_01`已完成全部三seed，正式啟動報告`batch_01_report.json`記錄**工程PASS、process_exit_code=0**；`results.json`及各seed的`result.json`保存完整結果。但這套配方沒有保住已有碰拍，也沒有取得合法回球，故本批**效用FAIL，否決直接延長相同配方**。所有seed都完成64次更新、按事前規則使用最後checkpoint，沒有挑中途模型或換seed。

| Training seed | BC初始碰拍／5 | R最後碰拍／5 | 初始→最後五球平均Q | 最後合法／5 |
| --- | ---: | ---: | ---: | ---: |
| 7101 | 3 | 1 | .0950 → .0243 | 0 |
| 7102 | 4 | 1 | .1331 → .0499 | 0 |
| 7103 | 3 | 1 | .0980 → .0228 | 0 |

初始合法亦全0。最後三個策略都只在10818有有效碰拍：7101／7103為out，7102為wrong_bounce，其餘四球沒有有效碰拍；miss、out仍在五球分母內。磁碟重載後，全部15球的`raw_id／hit／outcome`與最後評估一致，沒有據此宣稱完整數值軌跡一致。訓練中偶有更好的單球離拍品質，只是診斷線索；訓練完成回合也沒有合法回球，不能用較好中途片段覆蓋最後模型的退化。

實際成本為每seed98,304次PPO transitions加1,536次Critic預熱，三seed合計**299,520次訓練／預熱互動**。流程wall time **2,536.51s**，約**0.705小時GPU占用**，包含流程內評估，未包含Kit啟動，亦不是GPU核心純計算時間；評估互動沒有混入上述transition數。此次文件同步只讀既有報告及重載結果，沒有重跑仿真或驗證。

首配方的精確來源差異保存在`batch_01/source.patch`，SHA256為`5d38326a38098690b531e9ba77f542add76f7030282fa361c7bca2a3639aa584`，搭配原protocol的來源SHA保留重建依據；報告、checkpoint、來源receipt及前述CPU負結果均不改寫。本批同時改了多項配方，只能否決這次整體配置的有效性，尚不能將退化唯一歸因於anchor、探索、Critic或reward。R的品質計算與更新元件仍供下一個有合法基礎的獨立候選使用，不把保留元件寫成已證明學習有效。

下一個候選已依[pace_return_synthetic.json](../../configs/pace_return_synthetic.json)接合並啟動：`half-table-return-synthetic-v1`使用已讀的Z=2.3m、Y±.015m合成開發分布，從既有M7.4 A三seed Actor轉移，在新R目標下預熱Critic，先研究能否保住並改善已有合法回球、尤其7102。這同時改變分布與Actor起點，不能當成只改reward的因果對照，也不能據其結果宣稱五顆DeepMind球已解決。

### 2026-11-30：合成候選三seed完成，改善與退化並存

`synthetic_01`由session62351執行完畢，`results.json`記錄工程PASS，三seed皆以`batch_budget`結束。來源及配置已寫入`.agents/runs/foundation/m7/return_study/synthetic_01/protocol.json`，執行期間保持凍結。三seed沿原順序7101／7102／7103，各自載對應的歷史A最後Actor；沒有挑7101複製三份，也沒有把第一批退化後的五球策略當起點。原A每seed已有6,144次訓練互動，預訓練成本另外列，不稱從零學習。

新`airbot-m74-a-actor-transfer-v1`配置綁定原`m74/ab/protocol.json`、整合`verification.json`、`gates/combined.json`及三個checkpoint SHA。來源鏈為「獨立整合驗證→combined重播→各A權重」；combined已在`main 8b76dd7`對三個Actor重播7511前16球，合法16／2／16。新helper保留歷史來源、整合來源與當前來源映射，物理／控制／配置來源仍須相符；本地R的env／guidance擴展另記實際SHA，不改舊receipt。載入前檢查seed、A組、最後iteration16、cfg、來源及完整網路shape/dtype/finite，只拷貝`actor.*`，不載歷史Critic、optimizer、std或RNG。定向CPU已確認三seed轉移與失敗拒絕行為；本批開始再以R的實際初始評估前16球核對歷史`env／hit／outcome`。

同一`train_return`現在按`serve_bank`選分支：五球仍使用原bank；合成配置為`serve_bank=null`、`synthetic_serve={z_m:2.3,y_half_range_m:.015}`，用原`PaceEnv`的合成reset及`evaluate`。其餘位置／速度擾動沿`strike.json`，沒有改ready、工具、控制包絡或Actor觀測。合成訓練流在評估後獨立重新設seed，評估前後還原Torch RNG；每次開發評估固定已讀7511的32球，所有失敗留在分母。

本批的reward、gamma／lambda、固定std、Critic預熱及PPO更新配方與首批相同；保留項的參考改成載入的**歷史A Actor**。因此沿用的log欄位`bc_mean_shift_std`在這裡表示「相對歷史A均值的偏移，以.10 std為單位」，不是相對五球BC，更不是BC精度。新Critic仍只用新reward下完整回合預熱，沒有轉移舊A的價值函數。

配置每seed32×96×16＝49,152次PPO互動，加1,536預熱；全批上限**152,064次訓練／預熱互動**。每seed1,800秒，在新rollout前檢查，固定最後checkpoint；每8次更新評一次32球，收尾保存後重載重評。重跑命令如下，輸出目錄須尚未存在：

```bash
./run.sh --mode pace-return --pace-study-config configs/pace_return_synthetic.json \
  --pace-output .agents/runs/foundation/m7/return_study/new_synthetic_batch \
  --device cuda:0 --headless \
  --report .agents/runs/foundation/m7/return_study/new_synthetic_batch.json
```

runner另記`interrupted_training_episodes`：週期評估或收尾前，計算`elapsed>0`且尚無終局的訓練回合；它們已提供transition，但因重置而沒有結果。這是獨立的資料缺口計數，不把它們猜成成功或失敗，也沒有悄悄加入完成回合率分母。三seed分別完成708／751／741個訓練回合、中斷63／62／62個；這些訓練診斷仍不能取代完整32球評估。預熱中未完成片段照原MC遮罩排除，不屬此PPO中斷計數。

本次只讀三份`result.json`與`replay_evaluation`，完整結果如下。三seed均使用事前指定的第32輪最後模型，全部96球的`env／hit／outcome／target_success`在磁碟重載後一致，不據此宣稱完整數值軌跡相同：

| Training seed | 初始合法／32 | 最後合法／32 | 重載合法／32 | 最後／重載中央框命中／32 | 狀態 |
| --- | ---: | ---: | ---: | ---: | --- |
| 7101 | 32 | 32 | 32 | 0／0 | 32輪完成，保住原能力 |
| 7102 | 3 | 32 | 32 | 32／32 | 32輪完成，此開發集有改善 |
| 7103 | 32 | 5 | 5 | 0／0 | 32輪完成，原能力退化 |

7101的32/32是能力保留，不能描述成合法率提升。7102的中央框命中是實測結果，但R沒有goal輸入、也沒有中央目標reward；它仍不是三目標條件化策略。7103最後32球均碰拍，其中27球為`wrong_bounce`且全部記錄過`net_touched`，合法率從100%降至15.625%。第24輪曾有31/32合法，但本批選模規則是固定最後checkpoint，不能事後用第24輪代替失敗結果。故整批工程PASS，**三seed穩定保留／改善合法回球的效用FAIL**；不直接延長原配置，也不否定所有R元件或PPO可學性。

7103的最後八輪帶噪聲訓練有164/179個完成回合合法（91.62%），同期還有3個`unexpected_contact`、9個`wrong_bounce`、3個`out`；最後固定Actor均值評估卻僅5/32合法。這先提示「帶噪聲訓練與不加噪聲使用時的行為落差」，但訓練期間權重在變、來球也不是同一批，單憑這兩組統計無法歸因。其後用固定模型、相同32顆來球各評mean／sample一次，共64個計分回合，已重現落差；詳見下節。沒有新增runner或改成功規則。

本批實際**152,064次訓練／Critic預熱互動**，流程**1,978.07s，約0.549 GPU占用小時**；連同首批R，共451,584次互動、4,514.59s，約1.254 GPU占用小時。這兩批成本含流程內評估時間、不含Kit啟動，評估互動不混入transition數；歷史A／BC預訓練及另行std對照不包含於此累計。7511早已用於開發，並非獨立泛化證據；分布與初始化同時改變，也不是reward單因素因果對照。M8仍未實作，最終來球分布、測試集及三目標驗收仍須獨立完成，總Goal繼續。

### 2026-11-30：固定模型配對確認均值與採樣的落差

`mean_sample_probe/results.json`與正式`mean_sample_probe_report.json`記錄PASS，session44457、process exit0。同一7103第32輪checkpoint、相同7511的32顆來球，兩種模式的初始球狀態逐值相同；只改動作取Actor均值，或從該模型原有std=.10的Gaussian採樣（sampling seed8313）。兩種模式都碰拍32/32，但mean合法5/32、中央框0/32，sample合法32/32、中央框5/32。mean完整重現原最後結果，沒有用sample結果覆蓋既定的mean驗收。

這次固定了模型與來球，確認此checkpoint在這批已讀開發球上會因動作採樣方式產生明顯落差。它沒有證明噪聲越大越好、每個噪聲seed都成功，或三個training seeds皆可穩定採樣回球；更沒有回答更新為何把均值推到較差的位置。下一候選的目的，是讓訓練時遇到的動作更接近實際採用的均值動作，並驗證能否修復7103而保住其他seed，而非把一次隨機採樣成功當作交付。

資料流沿用`pace-eval`，新增R分支只載最後checkpoint及原reward／來球配置，逐一核對parent protocol、結果與checkpoint雜湊。`--pace-study-config`可提供`airbot-return-evaluation-v1` JSON，明訂seeds、modes、episodes、evaluation_seed、sampling_std及sampling_seed；sample std必須等於該checkpoint設定，合成回合數須為環境數的整倍數，避免多計padding。入口核對兩模式的初始球狀態與執行前後policy參數，不建立optimizer、不更新PPO或predictor，沿用原物理／事件／觀測。此次僅64個計分回合、32.09s，PPO／predictor更新均0，與訓練transition分開計成本；不是validation或正式測試。

重跑此已完成配對的命令如下，需既有本地模型與probe JSON，輸出目錄須尚未存在：

```bash
./run.sh --mode pace-eval \
  --pace-checkpoints .agents/runs/foundation/m7/return_study/synthetic_01 \
  --pace-study-config .agents/runs/foundation/m7/return_study/mean_sample_probe.json \
  --pace-output .agents/runs/foundation/m7/return_study/new_mean_sample_probe \
  --device cuda:0 --headless \
  --report .agents/runs/foundation/m7/return_study/new_mean_sample_probe_report.json
```

接續配置[pace_return_lower_noise.json](../../configs/pace_return_lower_noise.json)已執行第一段，**整批因runner檢查錯誤中斷，尚未三seed完成**。它明確綁定`synthetic_01`的三個最後模型、Critic及原凍結參考，各自續訓，不複製最佳seed；std由.10降至.03。因保留項以std正規化均值偏移，anchor係數由.02改為`.02×(.03/.10)²=.0018`，使相同raw action偏移的懲罰尺度不因降std變強。預定以新探索分布重新預熱已載入的Critic，另建fresh PPO optimizer；這是明確的新批續訓，不冒稱原optimizer／RNG的逐步恢復。配置預算仍各32輪加1,536預熱、固定最後模型，先安排7103再7101／7102。這是有依據的修復候選，並非單因素因果實驗；其第一段結果如下。


`lower_noise_01`的7103更新6輪後，固定均值從5/32恢復到32/32合法，重載相同、中央框仍0/32。訓練完成144回合中132合法；本輪KL=.020583觸發既定停損，所以使用此最後模型，不繼續加步數。已用9,216 PPO＋1,536預熱、133.18s。這是修復後的開發表現，與原歷史A的32/32相比屬恢復，不能說比A提升。

下一seed7101在更新前被初始化比較擋住，程序exit1。查明32球除`serve`外整份紀錄完全相同，包含落點、離拍、終局與reward；`serve`是環境重置次數，先跑7103後自然增加，不是來球身分。修復僅去除這項無效比較，保留真實球路與結果核對。7101未進預熱/PPO、7102未開始；後續新批只接這兩seed，不把7103重跑到理想結果。原`lower_noise_01`失敗報告、checkpoint及來源patch保留，不改舊hash。

另一本任務同步的[初始std研究](bc_initial_std.md#8-實測結果與決策2026-11-30工作包完成)提供五球中raw12250的隨機合法回球正例：固定BC7102、std=.1、repetition0，net=false、落點約[.141487,.331467]m。原R五球全0仍成立，但「五球完全沒有合法見證」已不再適用；該正例尚不是穩定回球能力，也未因此重開同一局部搜尋。


### 2026-11-30：低噪聲批次完成，但不能當成動態接球能力

三seed各自第一個低噪聲最後模型均為32/32合法，中央框7101/7102/7103為0/32/0。7103使用6輪，7101與7102各1輪就觸發事前KL>.02停止；三者最後KL約.02058/.02521/.02993。固定std縮小後仍用lr1e−5，連一次Adam都可能超出更新界線，因此不繼續同設定或放寬KL。這一段新增16,896訓練/預熱transitions、三seed已完成流程301.23s。模型分別保存在lower_noise_01/R_7103、lower_noise_remaining/R_7101及lower_noise_7102/R_7102。

前兩個root程序各exit1，原因依序為把累積reset編號當球身分，以及修復時新增了過強的整份浮點完全相等要求。7102的第二次初始重播只有兩球連續數值略異，最大落點差.512mm，32球分類全部相同。第二個修復退回原能力契約：完整分母、依序球身分、hit/outcome/net/target必須一致；數值差保留診斷，不事後制定恰好能過的容差，也不宣稱逐位重現。已完成seed不重跑，失敗report/protocol和其完整seed checkpoint分別保留；最後7102 session1415正常exit0。

**使用者指出這組來球過度集中，32/32不能證明機械臂會看球移動接球。此糾正成立。** Z2.3/Y±15mm小題目只能用來診斷保留技能、探索與均值執行差異；即使zero-action失敗，固定的一套抬拍/移拍動作仍可能處理整組，因此zero對照不足以證明反應式策略。這段沒有驗證相對固定動作的閉環優勢，不能記作M7能力通過。

原本準備接著在同窄分布加入goal的安排已撤下。goal source尚未開始，剛建立但未使用的配置已移除；三目標設計留作未來設計，現在回到位置/方向不同的來球，先建立能隨球調整且合法回球的能力。比較必須包含固定同一套動作，完整保留原五球失敗與較廣母集合，不能靠選容易球或把舊高反彈題目改名成最終分布。

### 2026-11-30：原五球的合法隨機動作已採集並可重播

使用獨立std研究中事先存在的BC7102/raw12250/repetition0正例，只重播原五球一次；12250合法後再以保存的完整16-env raw action批次重播一次。兩次都合法，沒有搜尋新noise seed。session26743 exit0，`legal_witness_capture/noise_witness.json`記completed/witness/replay/demonstration_usable全部PASS，共10個完整計分回合、22.842s、無BC/PPO更新。落點與事件按實測記錄，未改成功規則或物理。

採集重用tests/pace_bc_rollout.py的noise-witness階段與contact_bc.noisy_evaluation；固定NumPy SeedSequence[8400,7102,raw_id,0]，standard_normal先存float32再乘.1。每個首回合記pre-step actor觀測、raw action、球態、tick/phase；12250共52筆，其他四球的失敗和資料也保留。noise_witness.pt SHA為233bc95b4d27f85a1180845b21853e080ab970b43ef78b047123711e968477e8。動作播放沒有讀teacher作Actor輸入，也沒有正常步進直接寫狀態。

首次容器錯用uid1000/gid1000而非主機實際1001/1002，造成cache權限/Kit依賴啟動失敗；第二次改正身分後因既有protocol拒絕覆寫。第三次新輸出成功，前兩次0計分/0更新，log與partial protocol保留；不把它們記成物理失敗。後續命令必須用當前id。

這是**可用合法動作示範，不是自主策略已學會**。後續合法行為模仿與閉環保留已執行，結果見下節。若示範含拍緣/局部碰撞或高頻噪聲，其穩定性要靠學習後的實際回球評估回答，不先假稱一條動作就是通用解。

### 2026-11-30：合法動作模仿失敗，擴大來球後仍無自主合法回球

`legal_bc_01/results.json`記錄程序PASS／exit0、能力FAIL：三seed各自從原BC2起步，把原raw12250的109筆接觸資料換成52筆合法episode，其餘四球683筆保留，共735筆、每球權重.2；500次cosine lr1e-4→1e-5更新、固定最後Actor。共1500更新、51.399s，自主及重載碰拍2/5、1/5、1/5，12250全部miss。離線loss下降未轉成閉環成功，也未保住原接觸；沒有接著啟動PPO。

`legal_suffix_01/probe.json`沿既有接管入口，讓這三個失敗Actor於250ms/tick12改播已驗合法動作。自主／接管各一次，共6回合，皆miss，0合法、0可用新後綴，35.129s；13欄prefix與控制記憶一致，正常運動state write0。這只否決該切點／偏離狀態的固定後綴，不證明所有恢復方式不可行，亦不能把失敗後綴當成功標籤。`traces.npz`保存後續控制診斷所需資料，未掃其他切點。

隨後以`dynamic_course/manifest.json`明定位置／方向不同的開發課程：原343個合格初態沿raw-ID分成train201、validation69、已審test73；以train初速度中位5.056000793263065m/s取慢101。反彈左右×vy正負四格45/8/8/40，完整201為87/15/21/78。`pace_serves.DynamicServeBank`保留原ID／初態／split及零旋近似，訓練抽樣四格各25%、格內均勻；`PaceEnv`接同一資料，`pace_bank.evaluate_bank`分batch計完全部指定ID並排除padding。評估每ID等權，不用課程抽樣權重美化總率。11項定向CPU及一項快慢回合／padding檢查的既有PASS支持接口，並非能力結論。

`dynamic_course/baseline_01/results.json`及`baseline_01_launch.json`確認404回合完整、程序exit0、155.517s、0次BC/PPO/predictor更新。原BC2三seed在101球碰拍3/11/2、合法全0，arm_fault8/5/5；對所有球播放同一條12250的52步動作，尾部hold最後action，碰拍5、合法1、arm_fault7，唯一合法仍12250。右側向外40球四種策略全部0碰拍；41個ID四策略皆out，原因仍待診斷，不能因此刪分母或宣稱不可達。這是比zero更直接的固定動作對照，仍不代表最佳固定策略。

目前只接好動態環境／評估：`train_return()`仍直接用`FixedServeBank`或固定窄合成分布，新課程訓練接合及101／201球訓練NOT_RUN。控制限制／觀測、ready與球路時限、資料覆蓋何者主導仍未知，不能把待完成的subagent分析當根因。使用者已手動暫停Goal；無本任務GPU訓練在跑。恢復後優先讀上述真實trace及逐球結果，以一個有依據的候選接續，窄題目的goal安排保持撤下。

主研究已記PPO／預熱468480 transitions，另合法BC1500 Actor更新；含所列流程及額外評估已量時5112.81s≈1.420 GPU程序占用h，非利用率積分，未含Kit啟動和中斷批次部分初始評估。歷史預訓練／獨立std工作包及CPU搜尋另列。本次交接只讀核對上述報告與程序、同步文件，未新增訓練／物理回合或整輪回歸。
