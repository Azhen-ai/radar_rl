# Task Adaptation Ideas

创新点二主要解决一个问题：

三个任务指标（检测、定位、抗欺骗）不是一直同等重要，而是希望根据当前状态，优先改善最差、最不满足要求的指标。

目前考虑三种实现方式：

- A. Adaptive Reward Weight
- B. Task-Conditioned Cross Attention
- C. Dynamic Agent Order

整体优先级：

A → B → C

A 是最基础、最容易实现的方案，优先完成。
B 在 A 的基础上增加网络层面的 adaptation。
C 最复杂，和 JointPPO 的自回归结构结合最紧，以实验管观察为主，暂不考虑写进论文。

---

## A. Adaptive Reward Weight


### 原理

普通做法是固定 reward：

$$
r
=
\lambda_1 r_{det}
+
\lambda_2 r_{loc}
+
\lambda_3 r_{spoof}
$$

三个权重训练过程中不变。

这里改成动态权重：

$$
r
=
w_{det}(s)r_{det}
+
w_{loc}(s)r_{loc}
+
w_{spoof}(s)r_{spoof}
$$

其中：

$$
w_k
=
\frac{\exp(\eta d_k)}
{\sum_j \exp(\eta d_j)}
$$

如果当前定位性能最差：

$$
d_{loc} > d_{det},d_{spoof}
$$

那么就会得到：

$$
w_{loc} > w_{det},w_{spoof}
$$

训练时自然会更关注定位性能。

核心思想就是：

> 当前哪个任务最差，就给哪个任务更大的优化权重。

---

### 实现

第一版可以尽量简单。

每个 step：

1. 计算三个当前任务指标；
2. 根据任务要求计算三个 gap（差距）；
3. 对 gap 做归一化；
4. 用 softmax 得到动态权重；
5. 重新计算 reward；
6. 用普通 JointPPO 更新。

大致流程：

$$
\text{Task Metrics}
\rightarrow
\text{Task Gap}
\rightarrow
\text{Dynamic Weight}
\rightarrow
\text{Reward}
\rightarrow
\text{JointPPO}
$$

第一阶段先只做这一版。

因为它实现简单



---

### 需要注意的点
1.权重切换不能太激烈；2.若 \(w=f(s)\) 且映射固定，避免构成 non-stationary reward；3。三个 reward component 必须先处理尺度问题。这里是 A 最容易被问到的地方。


### Task information input
（加快训练）
可以将当前 task gap：

$$
[d_{det},d_{loc},d_{spoof}]
$$

或 dynamic weight：

$$
[w_{det},w_{loc},w_{spoof}]
$$

作为额外输入提供给 Actor / Critic。

如果这些变量能够由当前 state 唯一确定，并且任务要求固定，那么这一步并非理论上必须，但可以显式告诉网络当前任务的优化重点，降低网络自行推断 task preference 的难度。

其中对 Critic 尤其有帮助，因为当前 return 与动态任务权重有关：

$$
V(s_t,w_t)
$$

通常比单纯：

$$
V(s_t)
$$

更容易表达不同任务偏好下的状态价值。


第一版可以先比较：

- fixed reward
- adaptive reward
- adaptive reward + task information input

---

## B. Task-Conditioned Cross Attention

### 基本想法

A 只是改变了“优化目标”。

但是策略网络本身还是普通 JointPPO。

所以可以进一步让每个agent知道：

> 当前应该更关注那些信息（cross attention）

也就是把：

$$
h_i \xrightarrow{\text{Cross Attention}} \{z_{det},z_{loc},z_{spoof}\},$$

---

### 原理

给三个任务分别构造一个 task token：

$$
z_{det},\quad
z_{loc},\quad
z_{spoof}
$$

每个 token 可以包含：

- 当前任务指标；
- 任务要求；
- 当前 gap；
- A 中计算得到的动态权重。

例如：

$$
z_k
=
f(m_k,m_k^{req},d_k,w_k)
$$

每个 radar 自己也有一个 embedding：

$$
h_i
$$

然后做 Cross Attention：

$$
\tilde h_i
=
CrossAttention(h_i,Z,Z)
$$

其中：

$$
Z=[z_{det},z_{loc},z_{spoof}]
$$

这样每个雷达在输出动作时，可以根据当前情况动态关注不同任务。

例如定位现在是主要瓶颈，那么网络理论上会更多利用 localization token 中的信息。

---

### 和 A 的关系

B 不建议单独做。

因为 Cross Attention 本身并不知道：

> 哪个指标是瓶颈。

所以最好是建立在 A 的基础上。

A 提供：

$$
d_k,\quad w_k
$$

B 把这些信息送入策略网络。

可以理解为：

A：

> 决定“现在主要优化什么”。

B：

> 让网络知道“现在应该重点关注什么信息”。

---

### 实现

整体结构可以是：

$$
\text{Task Metrics}
\rightarrow
\text{Gap}
\rightarrow
\text{Dynamic Weight}
$$

然后一部分进入 reward：

$$
w_k
\rightarrow
r
$$

另一部分构造 task token：

$$
(d_k,w_k)
\rightarrow
z_k
$$

再和 radar embedding 做 Cross Attention：

$$
(h_i,Z)
\rightarrow
\tilde h_i
$$

最后：

$$
\tilde h_i
\rightarrow
JointPPO
\rightarrow
a_i
$$

---

### 优点

相比 A，B 的优点主要是：

1. 不只是 reward 在变，policy 本身也能感知当前任务状态；
2. 不同 radar 可以对不同任务产生不同 attention；
3. 对任务切换可能有更好的 adaptation；
4. 网络结构上比简单 adaptive reward 更有创新性。

所以如果 A 实验有效，B 很值得继续做。

---

## C. Dynamic Agent Order

### 基本想法

这是三种方案里最复杂的一种。实验性质，大概率不做，不抱有期待进论文。

JointPPO 是自回归生成动作：

$$
\pi(\mathbf a|\mathbf o)
=
\prod_i
\pi(
a_{\sigma_i}
|
\mathbf o,
a_{\sigma_{<i}}
)
$$

其中：

$$
\sigma
$$

代表 agent 的决策顺序。

因为后面的 agent 可以看到前面 agent 的动作，所以：

> 谁先决策，理论上会影响后续协同。

因此可以考虑：

> 根据当前任务瓶颈，动态调整 agent order。

---

### 不能直接怎么做

不能简单写成：

> “定位差，就改变 agent order”。

因为“任务”只有三个，但是 radar 有很多个。

所以需要多一步：

$$
\text{Task Bottleneck}
\rightarrow
\text{Radar Contribution}
\rightarrow
\text{Agent Order}
$$

也就是先判断：

> 当前瓶颈任务下，哪些 radar 对改善这个任务最重要。

---

### Task-Conditioned Decision Value

可以给每个 radar 定义一个分数：

$$
S_i
=
\sum_k w_k G_i^{(k)}
+
\beta G_i^{coord}
+
\gamma G_i^{info}
$$

其中：

- \(G_i^{det}\)：radar \(i\) 对检测性能的潜在贡献；
- \(G_i^{loc}\)：对定位性能的潜在贡献；
- \(G_i^{spoof}\)：对抗欺骗性能的潜在贡献；
- \(G_i^{coord}\)：对协同的作用；
- \(G_i^{info}\)：当前信息价值。

这里的 \(w_k\) 直接使用 A 中算出来的动态任务权重。

如果定位现在是主要瓶颈：

$$
w_{loc}\gg w_{det},w_{spoof}
$$

那么：

$$
S_i
\approx
w_{loc}G_i^{loc}
$$

也就是主要根据“哪个 radar 对改善定位最重要”来排序。

---

### 实现

第一版不要学 order，直接规则排序即可：

$$
\sigma
=
argsort(S_1,\ldots,S_N)
$$

得到：

$$
S_{\sigma_1}
\ge
S_{\sigma_2}
\ge
\cdots
\ge
S_{\sigma_N}
$$

然后按照这个顺序进行 JointPPO 自回归动作生成。

例如：

$$
Radar_3
\rightarrow
Radar_1
\rightarrow
Radar_4
\rightarrow
Radar_2
$$

前面的 radar 相当于先给出一个关键决策，后面的 radar 再根据前面的动作进行协调。

---

### 原理上的意义

A 改变的是：

> 优化目标。

B 改变的是：

> 网络关注的信息。

C 改变的是：

> 多智能体的协同顺序。

所以 C 更像是：

$$
\text{Coordination Adaptation}
$$

并且它是三种方法里和 JointPPO 自回归结构结合最紧的一个。

---

### 难点

C 目前有几个需要实验验证的问题：

1. Dynamic order 会不会让训练变得不稳定；
2. Task-Conditioned Decision Value 怎么定义最合理；
3. 高贡献 radar 是否真的应该放在序列前面；
4. 固定 order、随机 order、动态 order 到底差多少；
5. 不同 agent order 对 JointPPO 性能到底有多大影响。

所以 C 不建议一开始就投入太多时间。

可以把它作为：

> 小规模探索 + 实验分析。

如果实验发现 order 对性能影响明显，再继续深入。

如果影响很小，也可以把它作为一个实验结论，而不是强行做成主要方法。

---

# Implementation Plan

目前建议实现顺序：

## Stage 1：优先完成 A

先做：

$$
JointPPO
+
Adaptive\ Reward
$$

主要验证：

> 根据任务 gap 动态调整 reward weight，能不能比固定权重更好地平衡三个任务。

这是目前优先级最高的部分。

---

## Stage 2：在 A 基础上完成 B

如果 A 有效果，再加入：

$$
Task\ Token
+
Cross\ Attention
$$

主要验证：

> 显式把任务状态输入 policy，能否进一步提高不同任务状态下的 adaptation。

---

## Stage 3：视情况研究 C

最后再研究：

$$
Dynamic\ Agent\ Order
$$

初期不做复杂的 learned ordering。

先比较：

- fixed order
- random order
- contribution-based order
- task-conditioned order

重点先看：

> agent order 本身到底重不重要。

如果实验差异明显，再继续研究更加复杂的 order learning。

---

# Summary

目前三种方案可以简单理解为：

### A. Adaptive Reward

解决：

> 现在应该优先优化哪个任务？

最基础，优先实现。

---

### B. Cross Attention

解决：

> 当前决策应该重点利用哪些任务信息？

建立在 A 的基础上，作为网络层面的进一步 adaptation。

---

### C. Dynamic Order

解决：

> 当前任务状态下，哪些 radar 应该先决策？

和 JointPPO 自回归结构结合最紧，但实现和验证最复杂，最后视实验结果决定是否深入。

总体路线：

$$
A
\rightarrow
A+B
\rightarrow
A+B+C
$$

其中：

- A：必须完成；
- B：主要扩展方向；
- C：实验驱动，小范围探索，效果明显再继续深入。