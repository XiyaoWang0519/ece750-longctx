# 128K Flash prefill + fine10 decode 组合验证（2026-11-03）

组合验证通过：reference prefill + full decode、Flash prefill + fine10 decode 均12/12答案正确、12/12正常EOS，无512-token截断。12对总耗时中位加速2.260×，范围2.139–2.371×。结论仅适用于本批128K合成题；没有重启1M或修改生产默认。

## 配对协议

沿用此前6道needle、6道two_hop，seed分别12000–12005、13000–13005，全部prompt哈希一致。每个后端独立完整prefill，按种子交替先后顺序；输出上限统一512。真实Kimi Linear 48B-A3B原revision，单张RTX PRO 6000 Blackwell 96GB，BF16，query tile512/KV tile4096，fine10使用原fine16 ranking和10%预算。两组都保留同一规模索引；它是匹配索引成本的full基线，不是省去索引的最简full实现。

计时从首个prefill开始到greedy生成结束，CUDA同步墙钟，包含CPU索引构建、GPU索引上传、选择/搬运/更新、模型forward和argmax，以及少量显存/finite诊断开销。不包括模型加载、tokenization、adapter分配及答案字符串解码；中间没有teacher forcing或cache reset。峰值只在每次prefill前重置一次，因此末尾decode_memory的peak字段覆盖整个测量流程。

## 结果

|指标|reference/full|Flash/fine10|
|---|---:|---:|
|答案正确|12/12|12/12|
|正常停止|12/12|12/12|
|prefill中位秒|126.350|53.388|
|索引上传/切换中位秒|0.01036|0.01054|
|生成阶段中位秒|5.208|4.278|
|总耗时中位秒|131.622|57.736|
|总耗时范围秒|123.976–147.065|53.347–66.303|
|生成token中位数（范围）|93（3–367）|97（3–287）|
|全程峰值allocated GiB（12次最大）|92.502|92.490|
|全程峰值reserved GiB（12次最大）|94.006|94.111|

配对总耗时比的中位数为2.260×；不是两列总耗时中位数之比。6/12对生成token完全一致，其余措辞/长度不同但评分正确。评分允许解释，要求仅出现唯一正确的七位访问码；不等同于严格只输出答案。输出长度不同，因此不能把生成阶段时间比解释为固定token吞吐加速。

组合路径每次decode均实际进入selected/fine10，层decode次数等于7×生成token数。应用层KV H2D payload为其实际访问历史全量搬运估计的10.0008%，即约减少90%；这不是PCIe硬件带宽测量。reference的selector traffic字段为零，因为full路径未使用这个计数器，不能据此声称reference没有KV搬运。

未发生终止运行的OOM，全部24次完成；reserved显存仍接近卡容量，不能将约0.012GiB的allocated差异解释为显著节省显存。

## 证据与限制

任务 `e7653650-786e-4103-a02d-9e89800137a1`，最终COMPLETE，24行质量记录、12个配对结果，所有gate通过。冻结源码、协议、输入哈希、完整原始答案、环境和汇总在 `results/kimi-prefill-fine10-combo-20261103/`。11项相关CPU测试通过；实卡完成后重新核对源码/协议、所有答案评分、配对数量、selected实际计数及计时字段。环境与此前多题对照一致。

这是对两个完整配置的同轮比较，不是四因素消融，不能精确分离Flash和fine10各自对总收益或措辞变化的贡献。每题每配置仅运行一次；12个种子仍共享语料，不能外推正式benchmark、任意自然任务或1M质量。原1M失败题的提取/组合归因仍未解决。此次结果提供128K组合可行性与本批答案质量证据，未更改默认reference，也未自动追加实验。

复算含计时/显存/traffic审计的摘要：

```bash
python3 analysis/summarize_kimi_prefill_fine10_combo.py --run results/kimi-prefill-fine10-combo-20261103 --output /tmp/combo-summary.json
```
