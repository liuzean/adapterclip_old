r"""实验O初始化补充串行：CRA9共同学习训练/测试，然后新建CRA训练/测试。

项目根目录运行：python .\models_test\run_pqa_cra_initializations.py
两组均继承H第14轮的完整PQA局部解码器和全局预测头；第二组仅CRA新建。
每个测试dataset/shot独立子进程，保存历史评价和共同评价，退出后再继续。
中断停止后续任务，并输出训练epoch/batch或测试dataset/shot；可status/resume。
"""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from pqa_cra_joint_workflow import main


if __name__=='__main__':
    main('joint_then_fresh',Path(__file__).stem)
