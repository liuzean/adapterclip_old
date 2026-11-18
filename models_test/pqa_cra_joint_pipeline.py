r"""实验O共同学习臂串行：CRA＋完整PQA预测头训练→该次best权重测试。

在项目根目录运行：python .\models_test\pqa_cra_joint_pipeline.py
只训练一次，测试六数据集1/2/4-shot，并分别报告两种输出。
失败/中断后停止后续任务，支持 --status 和 --resume_from。
请待其他GPU实验结束后再启动，不会自动管理或停止DictAS进程。
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pqa_cra_joint_workflow import main


if __name__ == '__main__':
    main('joint', Path(__file__).stem)
