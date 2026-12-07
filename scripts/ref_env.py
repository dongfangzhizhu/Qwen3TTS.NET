"""引导 Python 参考环境：qwen_tts 0.1.1 + transformers 4.57.3。

本文件只用于导出 golden / 对拍，不参与产品运行时。它把 uv 缓存里与
qwen_tts 匹配的依赖注入 sys.path，覆盖 miniconda3 中版本过新的包
（huggingface-hub / tokenizers），其余依赖复用 miniconda3。

使用方式：在导出脚本顶部 `import ref_env`，其余与常规 Python 一致。
"""
from __future__ import annotations

import os
import sys

# 必须在 import torch/transformers 之前设置，避免 transformers 误加载 TF 后端。
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_JAX", "0")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

_UV = "C:/Users/Administrator/AppData/Local/uv/cache/archive-v0"
# 顺序敏感：前面的先被 import 命中。
_PKGS = [
    _UV + "/PHtmWijrYZn1rR8K8G1pC",  # transformers 4.57.3
    _UV + "/KfLRLZmmhlKvhvFI2rdLH",  # huggingface_hub 0.36.2
    _UV + "/XFnHRU3oR2wYGytIiWNDE",  # tokenizers
    _UV + "/bxYUol6OYSo1bjXTTdcmy",  # qwen_tts 0.1.1
    _UV + "/2RKVeubsWwvzfffXO1GRz",  # sox
    _UV + "/Sh8L2zFw31nOwL-aOsmm5",  # onnxruntime
]

for _p in _PKGS:
    if _p not in sys.path:
        sys.path.insert(0, _p)
