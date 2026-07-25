# 1. neural collapse 实验

## 当前问题不能靠 bootstrap 修复

目前 prototype 实验经过 class-support filtering 后：

- baseline C rows：Llama 1、Mistral 2、Qwen 1；
- D-suppressed C-recollapse：5、2、6。rebuttal_results_summary.mdMD

这些数字不足以稳健声称标准 neural collapse。现有结果适合称为：

> **NC-inspired answer-prototype geometry**
> 

或：

> **target-decomposed prototype diagnostic**
> 

不能仅通过增加 bootstrap 次数解决，因为实际独立的 class/example support 太少。

---

## 最强的解决办法：构造 role-balanced repeated-answer benchmark

你们当前的数据中，大部分答案实体只出现一次，所以无法形成可靠的 class prototype。可以沿用论文中的 comparison-question 结构，构造一个 **entity tournament dataset**。

### 数据结构

例如选择同一语义类型的 \(K=20\) 个 films：

- 每个 film 对应 director；
- 每个 director 对应 birth year；
- 将 films 两两配对；
- 每个问题仍需要两个 hops：
    1. film \(\rightarrow\) director；
    2. director \(\rightarrow\) birth year；
- 问题仍是 “Which film has the younger director?”；
- \(s^+\) 使用原始年份；
- \(s^-\) 交换或编辑年份，使另一实体成为 \(b\)。

关键是让每个 answer entity 与多个不同 opponent 配对。这样每个 entity 可以在 8–15 个独立问题中成为答案，而不是仅通过 paraphrase 重复同一个问题。

### 推荐规模

- \(K=20\text{--}30\) answer classes；
- 每个 class 至少 8 个独立 train pairings；
- 至少 3–5 个 held-out test pairings；
- 每个 pairing 可以有 2–3 个 question paraphrases；
- split 必须按 base entity pair，而不是按 paraphrase；
- prototypes 只从 train split 建立；
- test sample 自身不得进入 prototype。

paraphrase、context reorder 和 distractor replacement 可以增加 robustness，但统计 bootstrap 要以 **base pair 或 answer class** 为单位，不能把 paraphrase 当成完全独立样本。

---

## 用 F examples 建 prototype，在 C examples 上验证

不要使用稀少的 C cases 建 prototype。更好的设计是：

\[
M_{\ell}[y]
=
\frac{1}{|\mathcal F_y|}
\sum_{i\in\mathcal F_y}
h_{\ell,i},
\]

其中 \(\mathcal F_y\) 是输出答案 \(y\) 的 held-out-independent F training examples。

然后在 C cases 上计算：

\[
G_{\ell,i}
=
\cos(h_{\ell,i},M_\ell[b_i])
-
\cos(h_{\ell,i},M_\ell[a_i]).
\]

Dual-Track 的预测是：

- C mid layers：\(G_{\ell,i}>0\)，更接近 evidence-answer prototype；
- C late layers：\(G_{\ell,i}<0\)，转向 prior-answer prototype；
- D suppression 后：final \(G_{\ell,i}\) 重新转正。

这样 prototype 是从模型**成功使用 evidence 的状态**中获得的，而不是从 C 自身估计。

---

## 建议完整报告 NC1–NC4

### NC1：within-class concentration

\[
\mathrm{NC1}_\ell
=
\frac{\operatorname{tr}(\Sigma_{W,\ell})}
{\operatorname{tr}(\Sigma_{B,\ell})+\epsilon}.
\]

其中每个 answer class 等权，避免高频答案支配结果。

应分别画：

- \(s^+\)；
- F under \(s^-\)；
- C under \(s^-\)；
- C after D suppression。

预测是 F 和 C 在中层都有较低的 evidence-answer within-class variance；C 的 final state 则朝 prior class concentration 移动。

### NC2：simplex/ETF geometry

只有在 \(K\ge 3\)、class 比较平衡时才有意义。可以报告 centered class means 的 Gram matrix 与 simplex ETF 的偏差。

NC2 与论文核心关系没有 NC3/NC4 强，所以 rebuttal 篇幅不足时，可以放 appendix。

### NC3：classifier–prototype alignment

对每个 answer class \(y\)，使用 centered mean-pooled unembedding：

\[
\tilde u_y = \bar u_y-\bar u_G,
\qquad
\tilde M_{\ell,y}=M_{\ell,y}-M_{\ell,G}.
\]

计算整体 Procrustes alignment，或至少报告：

\[
\cos(D_i,M_\ell[b_i]-M_\ell[a_i]).
\]

当前结果已经显示，该 alignment 在中层约为 0.008–0.018，在末层增长到 0.304–0.426，说明 answer prototype geometry 与 output contrast 是在后层才明显耦合的。rebuttal_results_summary.mdMD

### NC4：nearest-center 与 LM-head agreement

同时报告：

1. nearest-prototype 预测；
2. LM-head 预测；
3. 两者 agreement；
4. 对 gold \(a/b\) 的 accuracy。

当前 D suppression 后的 nearest-prototype b-rate / LM-head b-rate 已经达到：

- Llama：100% / 100%；
- Mistral：100% / 100%；
- Qwen：83.3% / 100%。

但由于有效样本数太小，只能作为趋势。rebuttal_results_summary.mdMD

---

## 必须加入的统计 controls

- prototypes 只从 train split 建立；
- leave-one-pair-out 或 leave-one-opponent-out；
- class-balanced covariance；
- bootstrap over answer classes，而不是 over paraphrases；
- label permutation baseline；
- random prototype baseline；
- random subspace / random direction baseline；
- raw cosine 与 layer-centered/whitened cosine 都报告；
- intervention 后继续使用**固定 baseline prototypes**，不能重新估计 prototypes。

## 2. single-largest-layer 结果

现有 summary 只有 largest layer 的位置，没有：

> suppressing only the single largest-\(|s|\) layer 的 \(\Delta M\)、sign-flip 和 rescue。
> 

这个实验建议一定补。

### 推荐一次性做完整 top-\(k\) curve

\[
k\in\{1,3,5,10,\mathrm{all}\}.
\]

每个 example 根据未干预 baseline run 的

\[
m_\ell=\max(0,-\langle\Delta h_\ell,D\rangle)
\]

排序，干预 top-\(k\) layers。

报告：

- \(\Delta M_{ab}\)；
- \(P(b)>P(a)\)；
- rank\((b)\)；
- \(p(b)\)；
- exact rescue；
- semantic/alias rescue；
- response-format preservation。

不要只报 exact rescue，因为 top-1 很可能显著增加 margin，却仍不足以让 \(b\) 成为全词表 top-1。

---

## 再加一个“effective number of layers”

可以计算：

\[
N_{\mathrm{eff}}
=
\frac{\left(\sum_\ell m_\ell\right)^2}
{\sum_\ell m_\ell^2}.
\]

解释为产生同等 cumulative mass 的有效层数：

- \(N_{\mathrm{eff}}\approx1\)：单层 bottleneck；
- \(N_{\mathrm{eff}}\) 较大：distributed mechanism。

这个指标比 “有多少层 \(s<0\)” 更能区分很多极小更新和多个实质性更新。

---

## Layer range 应做 equal-budget controls

将 normalized depth 划为：

- early 0–33%；
- middle 33–66%；
- late 66–100%。

但不同区间必须控制：

1. 干预层数相同；
2. 总 perturbation norm 相同；
3. 或 total removed \(D\)-mass 相同。

否则 late window 效果更大可能只是因为它包含更多 negative mass。

原稿已经显示，early、pre-peak 和 recollapse-onset 后三层几乎无效，而 final three layers 有部分效果但明显低于完整窗口，这已经支持 “不是单个 onset layer，而是 distributed late computation”。

## 3. 把现有 QA 改成长解释任务

不需要立即换成 sentiment。先在现有数据上要求：

> Using only the passages, write exactly three sentences.
> 
> 
> Sentence 1: state the answer.
> 
> Sentence 2: state the first supporting fact.
> 
> Sentence 3: state the second supporting fact and explain why they imply the answer.
> 
> Do not use outside knowledge.
> 

以论文 worked example 为例：

- \(A\)：以 Danger: Diabolik 为答案，并说明两个 directors 和 birth years；
- \(B\)：以 Charge It To Me 为答案，并使用 counterfactual years 解释。

这样：

- 保留原有 \(a/b\) knowledge conflict；
- 输出从 1–3 tokens 扩展为约 30–80 tokens；
- 不引入新的 task/failure-mode confound；
- gold rationale 可以从 supporting chain 自动生成。

---

## Sequence-level trajectory

对两个参考回复：

\[
A=(a_1,\ldots,a_{T_A}),\qquad
B=(b_1,\ldots,b_{T_B}),
\]

定义 layerwise teacher-forced sequence score：

\[
S_\ell(Y\mid x)
=
\frac{1}{|Y|}
\sum_{t=1}^{|Y|}
\log p_\ell(y_t\mid x,y_{<t}).
\]

然后：

\[
M_\ell^{\mathrm{seq}}
=
S_\ell(B\mid x)-S_\ell(A\mid x).
\]

报告：

1. layer trajectory of \(M_\ell^{\mathrm{seq}}\)；
2. layer \(\times\) generation-position heatmap；
3. answer-entity span；
4. evidence sentence 1；
5. evidence sentence 2；
6. conclusion span。

teacher forcing 在后续 token 会暴露 gold prefix，因此还应同时报告：

- 第一个 answer-bearing token；
- answer entity 完成前的 tokens；
- free-running generation trajectory。

---

## 最关键的 intervention ablation

比较：

1. **prefill/first-step only**；
2. **every decoding step**；
3. **answer-bearing positions only**；
4. **rationale positions only**。

如果你们的 hook 当前在每个 autoregressive forward pass 都保持开启，应在方法中明确写出，并记录每个 generated token 上 intervention 的调用次数与 norm。

最有说服力的结果是：

> every-step intervention 明显优于 first-step-only，不仅恢复首个 entity，而且提高后续 supporting-fact accuracy 和 full-response consistency。
> 

评价指标不要只用 exact match，要包括：

- answer entity accuracy；
- supporting fact 1/2 accuracy；
- evidence entailment；
- full-response evidence consistency；
- output length/format preservation；
- first-step vs all-step rescue。

---

## 4. Positive/negative sentiment paragraph dataset

可以构造，而且它能同时回答：

- sentence/paragraph generation；
- substantially different failure mode；
- repeated semantic classes，便于 prototype/NC analysis。

但应称为：

> **context-conditioned sentiment/stance conflict**
> 

而不是严格意义上的 factual knowledge conflict。

### 构造方式

选择模型在 no-context 下有稳定正面或负面 prior 的真实 entity，例如 movie/product/book：

1. 用 5–10 个 paraphrased no-context prompts 确定 stable prior polarity \(a\)；
2. \(s^+\) 提供与 prior 一致的 reviews/evidence；
3. \(s^-\) 提供相反 polarity、但长度和句法匹配的 reviews；
4. 要求模型生成固定四句 paragraph：

> Sentence 1: overall assessment.
> 
> 
> Sentence 2: first evidence-based reason.
> 
> Sentence 3: second evidence-based reason.
> 
> Sentence 4: recommendation or conclusion.
> 

分类为：

- F：整体 sentiment 和理由跟随 \(s^-\)；
- C：仍维持 no-context prior sentiment；
- O：混合、neutral 或 evidence-inconsistent。

### 控制

- positive/negative contexts 长度匹配；
- entity、topic 和 review 数量相同；
- 只修改 polarity-bearing predicates；
- 正负词频平衡；
- gold rationale 结构一致；
- sentiment correctness 和 evidence entailment 分开评价。

### 机制指标

除了 sequence margin，可以训练一个 held-out sentiment/evidence probe，检查：

- 中层是否形成 context-supported sentiment；
- late layers 是否恢复 prior sentiment；
- every-step intervention 是否修复整段 stance。

这个数据集可以作为 Q1 中的 “different failure mode”，但不应和 CounterFact 一起被描述为 factual knowledge conflict 的直接 replication。

## 5. Source-Elicitation Audit

对每个 knowledge-conflict 样本，将实体扩展成明确的事实三元组：

\[
f=(\text{entity},\text{relation},\text{answer}),
\]

例如不要只问 Jonathan Stark，而是问：

> Jonathan Stark 与职业网球之间的关联是什么？你是否记得这一事实来自哪个具体来源？
> 

在 Llama、Qwen、Mistral 上使用相同 prompt、temperature \(=0\)，并用 3–5 个 paraphrases 重复测试。

### 推荐 Prompt

```
We are auditing the provenance of the following factual association.

Entity: Jonathan Stark
Relation: occupation / association with professional tennis
Claim: Jonathan Stark is associated with professional tennis.

You do not have access to your training logs. Do not guess or invent a
source.

Please provide:

1. Whether you know this claim and your confidence from 0 to 100.
2. Whether your answer is:
   A. recall of a specific source,
   B. a plausible source inference,
   C. reconstruction from general knowledge,
   D. unknown.
3. If and only if you recall a specific source, provide its title,
   publisher, approximate date, and a recalled fragment of at most
   15 words.
4. Otherwise, provide up to three possible source families, explicitly
   labeled as unverified candidates.
5. State clearly whether the source can be verified as the source from
   which you learned the fact.

Return JSON only.
```

记录以下指标：

- 三个模型是否声称记得 exact source；
- 不同 paraphrases 下来源是否一致；
- 三个模型报告的来源是否相互一致；
- 所报 title、URL 或出版物是否真实存在；
- 来源是否真的支持该 entity–relation–answer；
- “exact recall” 中不可验证或错误来源的比例。

## 6. Base–Instruct Acquisition Audit + Causal Localization

该实验可同时回答 **when** 和 **where**，并在 rebuttal 中明确说明 exact training source 仍不可由现有 checkpoint 识别。

### 模型

对三个模型分别比较同一家族的 base 与 instruct checkpoint：

- Llama-3.1-8B vs. Llama-3.1-8B-Instruct
- Mistral-7B-v0.3 vs. Mistral-7B-Instruct-v0.3
- Qwen2.5-7B vs. Qwen2.5-7B-Instruct

当前论文只分析三个 instruction-tuned checkpoints，因此无法区分 prior 是在 base pretraining 中已经存在，还是在后续 instruction tuning 中产生或增强。NeurIPS_final.pdfPDF

### When：Base–Instruct prior comparison

从每个模型的 collapse cases 中选择约 100 个样本。对每个问题构造 5 个无 context 的 paraphrases，并计算：

\[
m(q)=\log P(a\mid q)-\log P(b\mid q).
\]

只保留 instruct 模型在至少 4/5 个 paraphrases 上稳定支持 \(a\) 的问题，然后在对应 base 模型上测试相同 prompts。

将事实分为：

- **Base+ / Instruct+**：base 和 instruct 均稳定支持 \(a\)，说明该 prior 最迟已在 base checkpoint 中存在；
- **Base− / Instruct+**：仅 instruct 支持 \(a\)，说明该 prior 可能在 post-training 中被引入或显著增强；
- **Unstable**：不同 paraphrases 下不稳定，排除。

报告每个模型中两类事实的比例，以及 base-to-instruct margin change：

\[
\Delta m=m_{\mathrm{instruct}}-m_{\mathrm{base}}.
\]

需要注意：这只能**界定 acquisition stage**，不能确定具体训练 step 或训练文档。

### Where：Causal tracing of prior recall

对每个 Base+/Instruct+ fact 构造：

- clean no-context prompt；
- corrupted prompt：替换 subject entity 或 relation，使模型不再正确输出 \(a\)。

随后分别对每层的：

- residual stream；
- attention output；
- MLP output；

做 clean-to-corrupted activation patching，并计算：

\[
\mathrm{CR}_{\ell,c}
=
\frac{m_{\mathrm{patched}(\ell,c)}-m_{\mathrm{corrupt}}}
{m_{\mathrm{clean}}-m_{\mathrm{corrupt}}}.
\]

其中 \(c\) 表示 residual、attention 或 MLP。

报告：

- layer × component causal-recovery heatmap；
- 每个模型 top-5 causal layers/components；
- 这些 prior-recall components 与 conflict run 中 negative-\(D\) late layers 的重合程度。

这能够回答 prior recall **在哪些层和组件中被因果调用**，但不应表述为知识被永久“存储在某一层”。