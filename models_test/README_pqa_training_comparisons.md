# O补充关闭CRA完整PQA预测头对照

加载固定H第14轮，关闭CRA路径，仅训练完整PQA局部解码器和全局预测头，包含预测头内部BN。冻结CLIP、VA、TA、RMA及PQA输入sharebn。

项目根目录运行：

```powershell
python .\models_test\train_pqa_head_no_cra.py
python .\models_test\test_pqa_head_no_cra.py --training_run .\results\train_pqa_head_no_cra\mvtec_seed10
```

沿用O的新流程训练参数、MVTec划分和参考episode，训练15轮，按源域像素三指标跨1/2/4-shot选优，包含epoch0。目标测试覆盖六数据集1/2/4-shot、seed10，保存候选完整输出和候选分数搭配固定H图的双输出，并记录历史及共同AP口径。

测试每个dataset/shot使用独立子进程，退出后释放资源。训练和测试均支持status、resume_from。实验保留全部配置、每轮权重、源域验证、逐图分数和六指标。浮点边界有数值容差，NaN/Inf及真实差异仍拒绝；不改变权重或参考图身份检查。

公共训练、模型、评价与合同文件同时为下一项五模块实验提供复用接口；后续提交添加其独立入口和两组串行调度。
