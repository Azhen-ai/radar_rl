# Innovation 1: Physics-Guided Action Generation

1. 明确局部参考方向由物理公式推导得到，例如检测、定位和抗欺骗对应的参考方向：
   $$
   (g_i^{det}, g_i^{loc}, g_i^{spoof})
   $$。

2. 物理模型只提供 **recommendation**，最终决策仍然来自 RL。为避免物理先验对动作空间限制过强，可以加入一个较小的 **residual action**：

$$
d_i
=
\operatorname{Norm}
\left(
\lambda_{det}g_i^{det}
+
\lambda_{loc}g_i^{loc}
+
\lambda_{spoof}g_i^{spoof}
+
\rho\Delta d_i^{RL}
\right).
$$

其中，前三项表示对三个物理参考方向进行组合；

$$
\Delta d_i^{RL}
=
[\tanh z_x,\tanh z_y]
$$

是 JointPPO 额外输出的小幅修正量，并限制：

$$
\rho \ll 1.
$$

其中 \(\rho\) 可作为实验超参数。

整体可以理解为：

$$
\boxed{
a_i
=
a_i^{physics}
+
\rho a_i^{residual}
}
$$

即：**物理模型负责提供有依据的局部运动方向，JointPPO 负责组合这些方向，并通过 residual action 保留一定的策略自由度。**
