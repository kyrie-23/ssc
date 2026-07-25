### 1. Balanced/O-free probe 与 output-independent evidence direction

至少报告：

- F/C-only，1:1 balanced；
- O 占比从 0、0.5、1 倍逐步增加；
- class-weighted Ridge；
- 5–10 个 resampling seeds；
- \(V\) 在不同训练集下的 pairwise cosine；
- train on F, test on C；反向再做一次。

更强的版本是新建 \(V_{\text{evid}}\)，不以最终 output margin 为 target。可以使用 paired \(s^+\)/\(s^-\) 或 \(s^-\)/\(s^0\) states，并报告：

\[
\cos(V_{\text{evid}},V_{\text{margin}}),\qquad
\cos(V_{\text{evid}},D).
\]

如果 \(V_{\text{evid}}\) 在 C cases 中仍能解码 evidence，同时与 \(D\) 近正交，你们才有很强的理由保留 “knowledge/evidence direction”。

### 2. 30B replication

qwen3.5 35b
gemma4 31b

建议优先选 **CounterFact**，因为现有补实验中这里 recollapse 数量最多。并在原paper中HotpotQA, 2WikiMultihopQA, MuSiQue 三个数据集中选取一个
最低 sufficient package：

- 至少 50 个 recollapse cases；
- F/C trajectory；
- full lens vs fixed-D lens；
- \(V\)-\(D\) cosine；
- V-only vs D-only intervention；
- 不必一次重跑所有九个原始 cells。

若 200 examples 无法得到足够 C cases，应扩大采样，而不是用很小的 \(n\) 作强结论。

### 3. Target-decomposed NC3/NC4 + intervention


需要报告：

- final-token state 与 \(M[a]\)、\(M[b]\) 的分别对齐；
- \(D\) 与 \(M[b]-M[a]\) 的 alignment；
- nearest-prototype prediction 与 LM-head prediction 的 agreement；
- F、C、\(s^+\)、\(s^-\)、\(s^0\) 分开画；
- 在 \(-D\) suppression 后使用**固定 baseline prototypes**重新计算。

理想结果是：

1. C 在中层仍表现出 \(b\)-related structure；
2. 末层只增强 \(a\)-prototype alignment；
3. D suppression 后，late \(a\)-alignment 和 NC4 prior agreement 显著减弱；
4. 中层 evidence geometry 不被破坏。

**统计上必须注意：**

- prototypes 只能从 train split 构造，test split 评估；
- 不能用测试样本自身参与 class mean；
- 每个 answer class 必须有多个样本；
- singleton answer identities 应过滤或重新定义 class；
- 如果类别支持不足，不宜直接使用标准 “neural collapse” 术语。

### 4. Layer distribution 与 top-\(k\) ablation

报告：

- 每个 example 中 \(s_\ell=\langle\Delta h_\ell,D\rangle<0\) 的层数；
- negative D-mass 的总量和 rescue 的相关性；
- largest-\(|s|\) single layer；
- top-1、top-3、top-5、all-negative layers；
- early/mid/late windows；
- layer count 与 cumulative mass 哪一个更能解释 rescue。



### 5. Additive V/D 与 evidence-difference patching

至少做：

\[
h_\ell\leftarrow h_\ell+\alpha V_\ell,\qquad
h_\ell\leftarrow h_\ell+\alpha D,
\]

并确保两者的 perturbation norm 相同。需要同时 sweep 正负方向。

Patching 建议使用：

\[
\delta_\ell=h_\ell(s^-)-h_\ell(s^0)
\]

而不是把不同问题的 F hidden state 整块替换进 C，因为后者混入 answer identity 和 prompt semantics。

### 6. Rescue ceiling geometry

除现有人工 annotation 外，增加：

- intervention 前后 \(b\) 的 vocabulary rank；
- \(p(b)\)；
- top-\(k\) 中 b-related tokens 的总概率；
- \(u_b\) 与 B-related 输出的 cosine；
- 与 frequency/answer length 匹配的随机 token baseline；
- second-stage pairwise direction\[
D_2=u_b-u_{\hat y},
\]其中 \(\hat y\) 是第一次 intervention 后最高分的错误 token。

若 \(D_2\) 显著提高 exact rescue，这会直接支持“第一阶段 D 太 coarse-grained”的解释。