"""实验O新建CRA补充臂测试：六数据集1/2/4-shot，历史与共同评价同次保存。"""
from pathlib import Path

from pqa_cra_joint_test import main


if __name__ == '__main__':
    main('fresh_joint', Path(__file__).stem)
