r"""依次运行O无CRA完整预测头对照的训练／测试，再运行实验P五模块训练／测试。

项目根目录：python .\models_test\run_pqa_training_comparisons.py
每组测试包含六数据集1/2/4-shot，逐条件子进程退出清理后继续。
中断记录当前阶段、训练epoch/batch或测试dataset/shot，支持status和resume_from。
"""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from pqa_training_routes_workflow import main


if __name__=='__main__':
    main(Path(__file__).stem)
