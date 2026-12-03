"""训练循环：前向 -> loss -> 反向 -> 梯度累积 -> 裁剪 -> AdamW 更新
-> cosine warmup 调度 -> 定期验证(PPL) -> checkpoint。TODO 阶段3
"""


def train(model_cfg, train_cfg):
    raise NotImplementedError


if __name__ == "__main__":
    from config import get_config
    mcfg, tcfg = get_config()
    train(mcfg, tcfg)
