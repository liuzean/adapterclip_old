r"""实验P：冻结CLIP，从第1轮共同训练VA、TA、完整PQA、RMA、CRA。

项目根目录运行：python .\models_test\train_five_adapters_scratch.py
候选五模块全部新建，完整PQA包含输入BN、局部解码器和全局预测头。
"""
from pathlib import Path

from pqa_training_routes_train import main


if __name__ == '__main__':
    main('five_scratch', Path(__file__).stem)
