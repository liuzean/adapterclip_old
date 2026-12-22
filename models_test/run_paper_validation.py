"""P1 八集同协议重评 → P2 VisA 选参后测 MVTec → P3 八集原 A 增强对照。

默认每个 shot 一个子进程。加 --share_shots 后，按方法和数据集共享三种
shot 的查询编码和去重参考图，分开保存各 shot 的结果。续跑沿用原设置。
"""
from paper_validation import main


if __name__ == '__main__':
    main((1, 2, 3))
