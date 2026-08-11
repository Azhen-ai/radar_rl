"""上下游 JSON 接口。

负责：
- 读取目标/探测器参数
- 单位转换
- 配置解析
- 输出规划结果 JSON
"""

import json


def load_input(path):
    # TODO
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_output(data, path):
    # TODO
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
