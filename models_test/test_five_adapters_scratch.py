"""实验P测试：VA、TA、PQA、RMA、CRA从首轮共同训练后的六数据集测试。"""
from pathlib import Path

from pqa_training_routes_test import main


if __name__ == '__main__':
    main('five_scratch', Path(__file__).stem)
