r"""实验O对照补充：关闭CRA，仅训练H14初始化的完整PQA局部／全局头。

项目根目录运行：python .\models_test\train_pqa_head_no_cra.py
与新建CRA共同学习组使用相同MVTec划分、逐批参考、训练预算和源域选优。
"""
from pathlib import Path

from pqa_training_routes_train import main


if __name__ == '__main__':
    main('head_control', Path(__file__).stem)
