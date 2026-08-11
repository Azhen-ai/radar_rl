"""项目入口：只负责组装，不放具体算法逻辑。"""

from radar_rl import RadarEnvironment, RandomAgent
from radar_rl.training import train


def main():
    # TODO: 加载配置
    # TODO: 创建环境
    env = RadarEnvironment()

    # TODO: 后续替换为 PPOAgent / SACAgent
    agent = RandomAgent()

    # TODO: 启动训练或评估
    train(env, agent)


if __name__ == "__main__":
    main()
