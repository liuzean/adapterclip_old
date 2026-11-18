r"""实验O两臂串行：完整预测头训练→测试→CRA共同学习训练→测试。

在项目根目录运行：python .\models_test\run_pqa_cra_controls.py
这是两次训练，不是第三条训练路线；每份权重各输出双输出和完整输出。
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
    main('both', Path(__file__).stem)

