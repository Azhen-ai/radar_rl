"""
multi_detector_planner_safe.py

N个探测器协同对1个目标的优化部署。
目标：最大化综合探测概率、最小化定位误差（RMSE）。
约束：探测器机动能力、威胁区回避、探测器间距。
增加了防止 NaN/Inf 的机制。
"""

import numpy as np
import math
from math import pi
from scipy.optimize import minimize, NonlinearConstraint
from scipy.special import erfc, erfcinv
from scipy.stats import norm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# -----------------------
# 常量
# -----------------------
R_earth = 6371000.0  # 地球半径 m
k_B = 1.380649e-23
T0_default = 290.0


# -----------------------
# Q函数工具
# -----------------------
# def Q(x):
#     return 0.5 * erfc(x / np.sqrt(2.0))
#
# def Qinv(p):
#     return np.sqrt(2.0) * erfcinv(2.0 * p)


# -----------------------
# SNR 与 探测概率（加安全裁剪）
# -----------------------
def compute_snr_per_sensor(P_t, G_t, G_rj, f, R_j, B_j, F_j):
    """
    计算第j个侦察设备的线性功率信噪比SNR_j。

    参数:
    P_t : float - 辐射源峰值功率
    G_t : float - 辐射源天线增益
    G_rj : float - 第j个侦察设备的天线增益
    f : float - 电磁波的频率（Hz）
    R_j : float - 第j个侦察设备与目标的距离（m）
    B_j : float - 第j个侦察设备接收机的等效噪声带宽（Hz）
    F_j : float - 第j个侦察设备接收机的噪声系数

    返回:
    SNR_j : float - 线性功率信噪比
    """
    # 添加安全检查，防止无效值
    if R_j <= 500:
        R_j = 500.0  # 设置一个最小距离值，避免为0或负数

    # 物理常数
    k = 1.38e-23  # 玻尔兹曼常数 (J/K)
    T_0 = 290  # 标准噪声温度 (K)

    # 计算系统总损耗L_j
    L_j = 32.44 + 20 * math.log10(f) + 20 * math.log10(R_j)

    # 波长λ计算
    c = 3e8  # 光速 (m/s)
    lbd = c / f

    # 计算SNR_j
    numerator = P_t * G_t * G_rj * lbd ** 2
    denominator = (4 * math.pi) ** 2 * R_j ** 2 * k * T_0 * B_j * F_j * L_j
    SNR_j = numerator / denominator

    return SNR_j


def detection_probability(P_fa, SNR):
    """
    计算高斯检测场景下的检测概率Pd。

    参数:
    P_fa : float - 虚警概率
    SNR : float - 信噪比

    返回:
    P_d : float - 检测概率
    """
    # 计算Q^{-1}(P_fa)
    threshold = norm.ppf(1 - P_fa)  # 即 Q^{-1}(P_fa)

    # 计算P_d = Q(Q^{-1}(P_fa) - sqrt(SNR))
    # 注意：这里SNR是线性值，且假设检验统计量的均值偏移为sqrt(SNR)
    P_d = norm.sf(threshold - np.sqrt(SNR))  # sf 是生存函数，即 1 - CDF = Q函数

    # print("P_d:", P_d)
    return P_d


# -----------------------
# 定位精度（RMSE近似，加防 NaN）
# -----------------------
def approx_rmse(station_positions, target_pos, sigma_theta, sigma_phi):
    """
    计算多基地无源测角雷达系统的三维定位精度理论下限（CRLB 的 RMSE）

    参数:
        station_positions: array-like, shape (N, 3) —— 各接收站位置
        target_pos: array-like, shape (3,) —— 目标位置 [x, y, z]
        sigma_theta: float or array-like (N,) —— 方位角测量标准差（弧度）
        sigma_phi: float or array-like (N,) —— 俯仰角测量标准差（弧度）

    返回:
        rmse_crlb: float —— 三维定位误差均方根下限（RMSE of CRLB）
    """
    target_pos = np.array(target_pos, dtype=float)
    station_positions = np.array(station_positions, dtype=float)
    N = station_positions.shape[0]

    # 支持标量输入自动广播
    if np.isscalar(sigma_theta):
        sigma_theta = np.full(N, sigma_theta, dtype=float)
    else:
        sigma_theta = np.array(sigma_theta, dtype=float)

    if np.isscalar(sigma_phi):
        sigma_phi = np.full(N, sigma_phi, dtype=float)
    else:
        sigma_phi = np.array(sigma_phi, dtype=float)

    # 初始化雅可比矩阵 H (2N x 3) 和噪声协方差逆矩阵 Rinv (2N x 2N)
    H = np.zeros((2 * N, 3))
    Rinv = np.zeros((2 * N, 2 * N))

    for i in range(N):
        r_i = station_positions[i]
        dx, dy, dz = target_pos - r_i
        rho = np.sqrt(dx**2 + dy**2)  # 水平距离
        Ri = np.sqrt(dx**2 + dy**2 + dz**2)  # 斜距

        # 避免除零（数值稳定）
        if rho < 1e-12:
            rho = 1e-12
        if Ri < 1e-12:
            Ri = 1e-12

        # 计算当前站的角度（用于雅可比）
        theta_i = np.arctan2(dy, dx)
        phi_i = np.arctan2(dz, rho)

        # 雅可比向量：dθ/d[x,y,z]
        j_theta = np.array([
            -np.sin(theta_i) / rho,
            np.cos(theta_i) / rho,
            0.0
        ])

        # 雅可比向量：dφ/d[x,y,z]
        cos_phi = np.cos(phi_i)
        sin_phi = np.sin(phi_i)
        sin_theta = np.sin(theta_i)
        cos_theta = np.cos(theta_i)

        j_phi = (cos_phi / Ri) * np.array([
            -sin_theta * sin_phi,
            -cos_theta * sin_phi,
            1.0
        ])

        # 填充雅可比矩阵 H
        H[2*i, :] = j_theta    # theta_i 对应行
        H[2*i+1, :] = j_phi    # phi_i 对应行

        # 填充噪声协方差逆矩阵 Rinv
        Rinv[2*i, 2*i] = 1.0 / (sigma_theta[i] ** 2)
        Rinv[2*i+1, 2*i+1] = 1.0 / (sigma_phi[i] ** 2)

    # 计算 Fisher 信息矩阵 J = H^T @ Rinv @ H
    J = H.T @ Rinv @ H

    # 数值稳定：防止矩阵奇异
    J += np.eye(3) * 1e-18

    try:
        C = np.linalg.inv(J)  # CRLB 协方差矩阵
        rmse_crlb = np.sqrt(np.trace(C))  # 总体定位 RMSE 下限
    except np.linalg.LinAlgError:
        # 若不可逆，返回无穷大（表示定位不可实现）
        rmse_crlb = np.inf

    return rmse_crlb


# -----------------------
# 目标函数
# -----------------------
def composite_objective(flat_vars, N, params):
    det_positions = flat_vars.reshape((N, 3))
    target_pos = params['target_pos']
    dists = np.linalg.norm(det_positions - target_pos, axis=1)

    # 每个探测器的SNR
    snr_list = []
    for j in range(N):
        snr = compute_snr_per_sensor(
            params['peakPower'], params['Gt'], params['Gr'],
            params['carrier_freq_hz'], dists[j],
            params['bandwidth_hz'], params['noise_figure_db'],
            # L_sys=params.get('L_sys', 1.0), T0=params.get('T0', T0_default)
        )
        snr_list.append(snr)
    snr_list = np.array(snr_list)

    # Pd
    Pd_list = detection_probability(params['pfa'], snr_list)
    Pd_comb = 1.0 - np.prod(1.0 - Pd_list)

    # RMSE
    rmse = approx_rmse(det_positions, target_pos,
                    params['angle_std_theta'], params['angle_std_phi'])

    score = Pd_comb / (1.0 + rmse)
    if np.isnan(score) or np.isinf(score):
        return 1e6
    return -float(score)  # 最小化负值


# -----------------------
# 约束条件（修正版）
# -----------------------
def build_constraints(N, params):
    cons = []
    max_move = params['speed'] * params['T']

    # 可达性
    for i in range(N):
        cons.append(NonlinearConstraint(
            lambda fv, i=i: max_move - np.linalg.norm(
                fv.reshape((N,3))[i] - params['init_pos'][i]
            ),
            0.0, np.inf
        ))

    # 威胁区
    for i in range(N):
        cons.append(NonlinearConstraint(
            lambda fv, i=i: np.linalg.norm(
                fv.reshape((N,3))[i] - params['target_pos']
            ) - params['threat_radius'],
            0.0, np.inf
        ))

    # 探测器间距
    Lmin = params['Lmin']
    for i in range(N):
        for j in range(i+1, N):
            cons.append(NonlinearConstraint(
                lambda fv, i=i, j=j: np.linalg.norm(
                    fv.reshape((N,3))[i] - fv.reshape((N,3))[j]
                ) - Lmin,
                0.0, np.inf
            ))
    return cons


# -----------------------
# 主求解器
# -----------------------
def plan_detector_positions(input_params):
    N = input_params['N']
    max_move = input_params['speed'] * input_params['T']

    # 初始猜测
    guess = []
    for i in range(N):
        init = input_params['init_pos'][i]
        vec = input_params['target_pos'] - init
        dist = np.linalg.norm(vec)
        step = min(dist, 0.5 * max_move)
        if dist < 1e-8:
            guess_pos = init.copy()
        else:
            guess_pos = init + (vec / dist) * step
        guess.append(guess_pos)
    x0 = np.array(guess).reshape(-1)

    # 约束
    constraints = build_constraints(N, input_params)

    res = minimize(
        fun=lambda x: composite_objective(x, N, input_params),
        x0=x0,
        method='trust-constr',
        constraints=constraints,
        options={'verbose': 2, 'maxiter': 200}
    )

    out_positions = res.x.reshape((N, 3))
    dists = np.linalg.norm(out_positions - input_params['target_pos'], axis=1)
    snr_list = np.array([
        compute_snr_per_sensor(
            input_params['peakPower'], input_params['Gt'], input_params['Gr'],
            input_params['carrier_freq_hz'], d,
            input_params['bandwidth_hz'], input_params['noise_figure_db']
        )
        for d in dists
    ])
    Pd_list = [detection_probability(input_params['pfa'], s) for s in snr_list]
    Pd_comb = 1.0 - np.prod(1.0 - np.array(Pd_list))
    rmse = approx_rmse(out_positions, input_params['target_pos'],
                       input_params['angle_std_theta'], input_params['angle_std_phi'])

    return {
        'success': res.success,
        'message': res.message,
        'positions': out_positions,
        'Pd_list': Pd_list,
        'Pd_combined': float(Pd_comb),
        'rmse': float(rmse),
        'fun': float(res.fun),
        'nit': res.nit
    }


def plot_result(init_pos, opt_pos, target_pos, params):
    """
    绘制探测器规划结果：
    - 初始位置
    - 优化后位置
    - 目标点
    - 每个探测器的可行域圆
    - 目标的威胁区圆
    """
    N = len(init_pos)
    init_xy = np.array([p[:2] for p in init_pos])
    opt_xy = np.array([p[:2] for p in opt_pos])
    target_xy = target_pos[:2]

    fig, ax = plt.subplots(figsize=(8,8))

    # 初始/优化/目标位置
    ax.scatter(init_xy[:,0], init_xy[:,1], label='Initial detectors', s=60, c='blue')
    ax.scatter(opt_xy[:,0], opt_xy[:,1], marker='^', label='Optimized detectors', s=80, c='green')
    ax.scatter([target_xy[0]], [target_xy[1]], marker='*', label='Target', s=150, c='red')

    # 画箭头（初始 -> 优化）
    for i in range(N):
        ax.arrow(init_xy[i,0], init_xy[i,1],
                 opt_xy[i,0]-init_xy[i,0], opt_xy[i,1]-init_xy[i,1],
                 head_width=10, length_includes_head=True, color='gray', alpha=0.6)

    # 画每个探测器的可行域圆
    max_move = params['speed'] * params['T']
    for i in range(N):
        circ = patches.Circle(init_xy[i], max_move, fill=False, ls='--', lw=1.5, color='blue', alpha=0.4)
        ax.add_patch(circ)

    # 画目标威胁范围圆
    threat = patches.Circle(target_xy, params['threat_radius'], fill=False, ls='-', lw=2, color='red', alpha=0.6)
    ax.add_patch(threat)

    # 标注
    for i in range(N):
        ax.annotate(f'I{i+1}', (init_xy[i,0], init_xy[i,1]), textcoords="offset points", xytext=(5,5))
        ax.annotate(f'O{i+1}', (opt_xy[i,0], opt_xy[i,1]), textcoords="offset points", xytext=(5,5))

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Detector Deployment with Feasible Region and Threat Zone")
    ax.axis('equal')
    ax.grid(True)
    ax.legend()
    plt.show()


def plot_result_3d(init_pos, opt_pos, target_pos, params, out_path=None):
    """
    绘制探测器规划结果 (3D版本)：
    - 初始位置 (蓝点)
    - 优化后位置 (绿三角)
    - 目标点 (红星)
    - 每个探测器的可行域球
    - 目标的威胁区球
    """
    N = len(init_pos)
    init_pos = np.array(init_pos)
    opt_pos = np.array(opt_pos)
    target_pos = np.array(target_pos)

    fig = plt.figure(figsize=(8,8))
    ax = fig.add_subplot(111, projection='3d')

    # 初始 / 优化 / 目标位置
    ax.scatter(init_pos[:,0], init_pos[:,1], init_pos[:,2], c='blue', label='Initial detectors', s=60)
    ax.scatter(opt_pos[:,0], opt_pos[:,1], opt_pos[:,2], c='green', marker='^', label='Optimized detectors', s=80)
    ax.scatter([target_pos[0]], [target_pos[1]], [target_pos[2]], c='red', marker='*', label='Target', s=150)

    # 箭头 (初始 -> 优化)
    for i in range(N):
        ax.quiver(init_pos[i,0], init_pos[i,1], init_pos[i,2],
                  opt_pos[i,0]-init_pos[i,0], opt_pos[i,1]-init_pos[i,1], opt_pos[i,2]-init_pos[i,2],
                  color='gray', arrow_length_ratio=0.1, alpha=0.6)

    # 可行域球
    max_move = params['speed'] * params['T']
    u, v = np.mgrid[0:2*np.pi:15j, 0:np.pi:10j]
    for i in range(N):
        x = init_pos[i,0] + max_move*np.cos(u)*np.sin(v)
        y = init_pos[i,1] + max_move*np.sin(u)*np.sin(v)
        z = init_pos[i,2] + max_move*np.cos(v)
        ax.plot_wireframe(x, y, z, color='blue', alpha=0.2, linewidth=0.5)

    # 威胁区球
    r = params['threat_radius']
    x = target_pos[0] + r*np.cos(u)*np.sin(v)
    y = target_pos[1] + r*np.sin(u)*np.sin(v)
    z = target_pos[2] + r*np.cos(v)
    ax.plot_wireframe(x, y, z, color='red', alpha=0.4, linewidth=1.0)

    # 标签
    for i in range(N):
        ax.text(init_pos[i,0], init_pos[i,1], init_pos[i,2], f'I{i+1}', color='blue')
        ax.text(opt_pos[i,0], opt_pos[i,1], opt_pos[i,2], f'O{i+1}', color='green')

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("3D Detector Deployment with Feasible Regions and Threat Zone")
    ax.legend()

    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return out_path
    else:
        plt.show()

# -----------------------
# 示例
# -----------------------
if __name__ == "__main__":
    # # 探测器数量
    # N = 3

    # 探测器初始位置 (x, y, z)，单位: 米
    init_pos = [
        np.array([100.0e3, 150.0e3, 0.0]),
        np.array([150.0e3, 200.0e3, 0.0]),
        # np.array([-20.0e3, -200.0e3, 0.0]),
        np.array([150.0e3, 100.0e3, 0.0]),
        # np.array([180.0, -120.0, 60.0]),
        # np.array([0.0, 260.0, 40.0])
    ]
    # 探测器数量
    N = len(init_pos)

    # 目标位置 (x, y, z)，单位: 米
    target_pos = np.array([0.0, 0.0, 0.0])

    # 参数配置
    params = {
        'N': N,
        'init_pos': init_pos,           # todo
        'target_pos': target_pos,       # todo
        'speed': 16.0,  # m/s            todo
        'T': 10e3,  # s -> 可行域半径 = 100 km            todo
        'threat_radius': 150e3,  # m -> 目标威胁区半径       todo
        'Lmin': 2000.0,  # 探测器间最小间距               todo
        'peakPower': 1400e3,  # W (发射峰值功率)
        'Gt': 20.0,  # dBi (发射天线增益)
        'Gr': 20.0,  # dBi (接收天线增益)
        'carrier_freq_hz': 3e9,  # Hz (载频)
        'bandwidth_hz': 400e6,  # Hz (带宽)
        'noise_figure_db': 1.8,  # dB (噪声系数)
        'pfa': 1e-6,  # 虚警概率
        'L_sys': 1.0,  # 系统损耗    todo
        'angle_std_theta': 0.001745,    # 俯仰角标准差
        'angle_std_phi': 0.001745,       # 方位角标准差
    }

    result = plan_detector_positions(params)
    print("\n=== 优化结果 ===")
    print("Success:", result['success'], "| Message:", result['message'])
    print("迭代次数:", result['nit'])
    print("探测器优化后位置 (m):")
    for i, p in enumerate(result['positions']):
        print(f"  Detector {i+1}: {p}")
    print("Pd per sensor:", result['Pd_list'])
    print("Pd combined:", result['Pd_combined'])
    print("Approx RMSE (m):", result['rmse'])

    plot_result(params['init_pos'], result['positions'], params['target_pos'], params)
    plot_result_3d(params['init_pos'], result['positions'], params['target_pos'], params)
