"""兼容旧 checkpoint：旧路径下保存的 dataclass 的 __module__ 是 config/model/data/tokenizer/utils，
重构后这些模块移到了 src 包下。加载旧 checkpoint 前 import 本模块，把旧名字注册为 src 的别名。"""

import sys
import src.config as _c
import src.model as _m
import src.data as _d
import src.tokenizer as _t
import src.utils as _u

sys.modules.setdefault("config", _c)
sys.modules.setdefault("model", _m)
sys.modules.setdefault("data", _d)
sys.modules.setdefault("tokenizer", _t)
sys.modules.setdefault("utils", _u)
