"""O补充对照测试：关闭CRA，只调整完整PQA局部/全局头后的六数据集测试。"""
from pathlib import Path

from pqa_training_routes_test import main


if __name__ == '__main__':
    main('head_control', Path(__file__).stem)
