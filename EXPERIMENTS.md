# 实验记录

> 每次调参前先 git commit 存档；实验后把超参和结果记在这里，并生成 loss/PPL 曲线。

## 实验1：基线（无 dropout）
- 超参：n_embd=64, n_head=4, n_layer=4, block=64, bs=16, lr=3e-4, warmup=100, wd=0.1, dropout=0.0, iters=2000
- train loss: 6.9276 -> 3.9996
- val loss: 5.964 / 5.832 / 5.869，PPL 389 / 341 / 354
- 结论：val 先降后升，过拟合明显

## 实验2：加 dropout=0.1
- 超参：同实验1 + dropout=0.1
- train loss: 6.9249 -> 4.6813
- val loss: 6.020 / 5.811 / 5.789，PPL 412 / 334 / 327
- 结论：val 持续下降，过拟合缓解（dropout 有效）

## 实验3：（待做）
- 计划：加大数据（train_chars 50000 -> 500000），重新 prepare

## 实验3：加大数据（5万→50万字符，18.6万 token）
- 超参：同实验2（dropout=0.1）+ train_chars=500000
- train loss: 6.9223 -> 5.3427
- val loss: 5.981 / 5.606 / 5.485，PPL 396 / 272 / 241
- 结论：过拟合大幅缓解（train-val 差距从 1.11 降到 0.14），val 持续下降，PPL 降到 241。数据是最有效的改进。

## 实验4：加大模型（n_embd 64->128, n_layer 4->6）
- 超参：n_embd=128, n_head=4, n_layer=6, block=64，数据18.6万token，dropout=0.1，iters=2000
- train loss: 6.9348 -> 4.8088
- val loss: 5.591 / 5.261 / 5.090，PPL 268 / 193 / 162
- 结论：模型容量加大后 train 和 val 全面下降，PPL 从 241 降到 162。train-val 差距 0.28，仍健康，还有余量。

## 实验5：多训几步（max_iters 2000->5000）
- 超参：同实验4 + max_iters=5000
- train loss: 6.9348 -> 3.8651
- val loss: 5.579 / 5.196 / 4.914 / 4.777 / 4.647 / 4.584 / 4.525 / 4.520 / 4.512
- PPL: 265 / 180 / 136 / 119 / 104 / 98 / 92 / 92 / 91
- 结论：PPL 从 162 降到 91，cosine 退火后半段红利吃到。val loss 后期趋于平稳（接近收敛），train-val 差距 0.64 有轻微过拟合苗头。
