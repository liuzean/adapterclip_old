r"""实验O初始化补充训练：新建CRA，与继承H14的两个完整PQA预测头共同学习。

项目根目录：python .\models_test\train_pqa_cra_fresh.py
CRA不加载第9轮参数；CLIP、VA、TA、RMA、PQA输入sharebn保持H14并冻结。
完整局部解码器和完整全局预测头保留H14初始化，从本训练阶段第1轮共同更新。
CRA9仅作为独立、冻结的K输出供体，不用于初始化本臂CRA。
"""
from pathlib import Path

from pqa_cra_joint_train import main


if __name__ == '__main__':
    main('fresh_joint', Path(__file__).stem)
