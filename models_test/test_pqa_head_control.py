"""实验O对照臂测试：冻结CRA，完整PQA预测头训练后，六数据集1/2/4-shot。"""
from pathlib import Path
from pqa_cra_joint_test import main

if __name__=='__main__':main('head_only',Path(__file__).stem)
