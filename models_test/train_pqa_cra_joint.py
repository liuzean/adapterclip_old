r"""实验O共同学习臂训练：共同更新CRA及完整PQA局部解码器、全局预测头。

项目根目录：python .\models_test\train_pqa_cra_joint.py
固定H第14轮＋CRA第9轮；所有其他模块和PQA输入sharebn冻结。
"""
from pathlib import Path

from pqa_cra_joint_train import main


if __name__ == '__main__':
    main('joint', Path(__file__).stem)
