# 相对耗时 simulator：训练候选与精度边界

这是独立于冻结 v5 和 workload v1 的本地研究入口 `analysis/kimi_delta_simulator.py`。目标是分辨 CPU/GPU 分工、串行/并发和预取方案之间的 2%–3% 差异。本轮只读取冻结模型 training 清单中的52份原始日志，未使用独立结果选择系数或方法，未执行SSH或GPU作业。

**结论：已实现并检验候选，但尚未证明能可靠分辨2%–3%的收益；不替换旧版本。** 所有候选、反例、覆盖缺口和失败试验均保留。

## 模型与验证

- 使用同一捕获、同一workload、同线程且只变化一个因素的配置对。先预测16步总耗时的相对比值，再得到时间节省比例 `1 - candidate / baseline`，不是吞吐提升百分比。
- 首轮候选：绝对耗时的长度/份额线性插值、对数长度插值；同捕获log-ratio直接插值；由成对差值约束得到的CPU份额相对成本曲线。后者需要连通的份额对照，缺失连通性就不预测。
- 第二轮加入现有17个轨迹几何特征：共享特征及执行/预取模式系数，联合拟合绝对耗时和成对差值；固定ridge0.01，差值损失权重0/1/4。未获得稳定改进的首轮证据保留。
- 外层17折：整组留出5个中间上下文长度、12个中间CPU份额；从所有来源移除该组之后才构造训练对和拟合。没有把同一路径的六次重复随机拆成训练/测试。
- 内层只用外层训练部分，再按组留出选择方法和估计误差分布。原v5全数据系数不用于CV预测。比较基线是各折重新拟合并由内层选择的绝对耗时方法，不是对原v5独立报告的直接新旧比较。
- 当前比较只限split后端、同线程、full/fine10已登记环境、16步；prefill、不同线程间比较、新硬件和请求排队不在覆盖内。1M/4K端点的外推没有验证，超出支持范围拒绝预测。

## 本轮结果与局限

详细数据见 `results/kimi-delta-dev-20261115/REPORT.md` 和各试验的 `validation.json`。共有1602条训练路径；17折在共同插值支持范围内评估4026条成对记录，另2790条因支持不全不计入比较，缺口明确保留。比较对重叠、部分路径出现在不同留出轴里，记录数不是独立样本数。

整组留出中实测耗时减少2%–3%的70条比较：第二轮候选方向正确57条，收益误差中位1.135个百分点、95分位3.388个百分点；绝对耗时基线方向正确58条。两个候选均未证明全范围的2%–3%分辨能力，不作精度提升宣称。

训练误差带是内层CV绝对差值误差的95分位，不是置信区间。总体经验覆盖高也不能证明“预测刚好小幅变快”这一子集可靠；验证JSON中的 `resolved_count` 仅记录误差带是否跨零的诊断计数，**不是最终接口认可的可靠结论**。发布的研究接口固定 `resolution=unresolved`、`recommendations_enabled=false`；`empirical_direction` 仅展示误差带的算术方向。

1602条训练路径中643条的六次重复最大最小跨度超过中位数的2%。这不是不可突破的噪声下限，也不是中位数的置信区间；它提示精细收益需要更好的成对采集与独立运行块证据。单次捕获内重复不能证明跨运行漂移已经被控制。

本轮是训练内部的自适应开发研究，不能冒充新独立认证。新候选若继续改进、将来固定，须另用未参与本轮查看/开发的独立留出验收。服务器现有独立矩阵继续只检验原冻结版本。

## 运行

从项目根目录运行，依赖Python和NumPy，不需要torch、GPU、VPN或服务器。

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -m analysis.kimi_delta_simulator train \
  --bundle examples/kimi-workload/models-v1.json \
  --output-dir /private/tmp/kimi-delta-new-training-run

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
python3 -m analysis.kimi_delta_simulator compare \
  --model results/kimi-delta-dev-20261115/candidate-v1/model.json \
  --query examples/kimi-workload/delta-comparison.json \
  --output /private/tmp/kimi-delta-comparison.json

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
python3 -m unittest tests.test_kimi_delta_simulator
```

输出必须是新路径，模型绑定预测代码SHA。训练输入仅从原冻结模型SHA绑定的training清单读取，拒绝holdout、数据哈希变化和不完整重复。几何候选查询只允许清单内训练baseline trace，在打开测量文件前检查登记；查询特征不读取候选耗时。插值候选只依赖已拟合模型和配置，不读取任何测量文件。

后续成对训练采集建议位于 `results/kimi-delta-dev-20261115/training-ab-protocol.md`：交替A/B与B/A、独立运行块、预先确定精度与预算，并在新训练后准备新的独立数据。本次没有为此提交、预排或修改任何服务器任务。
