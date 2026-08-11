"""PPO 算法骨架。

第一版可以先留空，待环境和 RandomAgent 跑通后再实现。
"""


class PPO:
    def __init__(self, *args, **kwargs):
        # TODO
        pass

    def select_action(self, observation):
        # TODO
        raise NotImplementedError

    def update(self, trajectories):
        # TODO
        raise NotImplementedError

    def save(self, path):
        # TODO
        pass

    def load(self, path):
        # TODO
        pass
