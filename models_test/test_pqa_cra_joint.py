"""实验O共同学习臂测试：CRA＋完整PQA预测头，六数据集1/2/4-shot。"""
from pathlib import Path
from pqa_cra_joint_test import main

if __name__=='__main__':main('joint',Path(__file__).stem)
