r"""实验O对照臂训练：冻结CRA，仅共同更新完整PQA局部解码器和全局预测头。

项目根目录：python .\models_test\train_pqa_head_control.py
固定H第14轮＋CRA第9轮；所有其他模块和PQA输入sharebn冻结。
"""
from pathlib import Path

from pqa_cra_joint_train import main


if __name__ == '__main__':
    main('head_only', Path(__file__).stem)
