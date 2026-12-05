# Op entry：调用方如何使用 kernel

[English](op_entries.md)

> 本文译自英文版，如有出入以英文版为准。

调用方（vLLM）从不直接 import kernel 包。它从 `amd_kernels.<category>` 导入一个 **op entry（算子入口）**，先问这个入口
能不能服务当前调用，能就调用它，不能就走自己原有的路径。本文介绍这套约定，并演示如何新增一个 kernel：给已有的
算子加一个新 shape，或者新增一个算子。

规则很少，以代码为准：

- 约定本身：[`amd_kernels/README.md`](../amd_kernels/README.md) 的 "Op entries" 一节；
- 基础组件：[`amd_kernels/routes.py`](../amd_kernels/routes.py)；
- 保证每个 category 都遵守约定的检查：[`tests/test_entry_convention.py`](../tests/test_entry_convention.py)。

## 三层结构

```mermaid
flowchart TB
    CAT["category：amd_kernels.activation、.attention、.gemm ……<br/>__init__.py 只做 re-export"]
    FAM["family：category/op_common<br/>算子入口、Routes 表、blocker、prepare"]
    P1["shape 包<br/>category/op_shape<br/>kernel.py、host.py、reference.py"]
    P2["shape 包<br/>另一个 shape"]
    CAT --> FAM
    FAM -- "Routes：key -> 包" --> P1
    FAM -- "Routes：key -> 包" --> P2
```

| 层级 | 例子 | 内容 | 调用方是否 import |
|---|---|---|---|
| Category | `amd_kernels/activation/__init__.py` | 重新导出各 family 的 `__all__`，没有逻辑 | 是，只 import 这一层 |
| Family | `amd_kernels/activation/clamp_silu_mul_mxfp8_common/` | 入口函数、`Routes` 表、实测的 `Rows` | 否 |
| Shape 包 | `amd_kernels/activation/clamp_silu_mul_mxfp8_i2304/` | 针对一个 shape 的 FlyDSL kernel、`reference.py`、README | 否 |

import 一个 category 不会加载任何 shape 包，也不会加载 FlyDSL；shape 包在它的 key 第一次被调用时才 import。

## 一个入口提供什么

| 函数 | 调用方什么时候用 | 作用 | 返回 |
|---|---|---|---|
| `<op>(...)` | 运行时 | 从输入 tensor 读出 shape key，调用 `Routes` 表指定的 shape 包 | 计算结果；不支持的 key 抛 `ValueError` |
| `<op>_blocker(...)` | 运行时，调 `<op>` 之前 | **参数和 `<op>` 完全相同**，只读 host 侧元信息 | `None` 表示有包能服务这个调用，且比调用方原有路径更快；否则返回原因 |
| `<op>_shapes()` | 任意时刻 | 列出支持的 key | `frozenset` |
| `prepare_<op>(...)` | 加载时，仅需要绑定权重或建状态的算子才有 | 把权重转成 kernel 的布局，建 workspace 和通信器，完成编译 | `Prepared` handle，或不能服务的原因 |

最小的一个 family，带 MXFP8 输出的 clamped SiLU-mul
（[`clamp_silu_mul_mxfp8_common/host.py`](../amd_kernels/activation/clamp_silu_mul_mxfp8_common/host.py)）：

```python
from amd_kernels.routes import Routes, check, first

_ROUTES = Routes("clamp_silu_mul_mxfp8", {2304: "amd_kernels.activation.clamp_silu_mul_mxfp8_i2304"})


def clamp_silu_mul_mxfp8_shapes() -> frozenset:
    return _ROUTES.shapes()


def clamp_silu_mul_mxfp8_blocker(gate_up, limit: float = 10.0, **kwargs) -> str | None:
    if gate_up.dim() != 2 or gate_up.shape[1] % 2:
        return "clamp_silu_mul_mxfp8: gate_up must be [rows, 2 * inter]"
    return first(_ROUTES.blocker(gate_up.shape[1] // 2),
                 None if str(gate_up.dtype).endswith("bfloat16") else "clamp_silu_mul_mxfp8: needs bf16 gate_up")


def clamp_silu_mul_mxfp8(gate_up, limit: float = 10.0, **kwargs):
    check(clamp_silu_mul_mxfp8_blocker(gate_up))
    return _ROUTES.package(gate_up.shape[1] // 2).clamp_silu_mul_mxfp8(gate_up, limit, **kwargs)
```

## `Routes` 与 `Rows`

- **`Routes(op, {key: module}, names)`**：shape key 到 shape 包模块路径的映射。对不支持的 key，`blocker(key)` 统一
  返回 "no kernel for ..." 格式的原因；`package(key)` 在第一次使用时 import 对应的包。
- **`Rows((lo, hi), ...)`**：kernel 实测比调用方原有路径更快的行数区间。blocker 把 `Rows.blocker(op, m)` 合并进自己
  的判断，调用方就不需要再维护一张行数表。在这些区间之外，算子本身仍然可以运行，供测试和 benchmark 使用。

例如 sparse MLA decode 这个 family 声明了 `_ROWS = Rows((1, 768))`，它的 blocker 是
`first(<shape 和布局检查>, _ROWS.blocker("sparse_mla_decode", q.shape[0]))`。

## Blocker 的规则

1. **参数和算子相同**，名字和顺序都一样。调用方可以先写 `args = (...)`，再分别调用 `<op>_blocker(*args)` 和
   `<op>(*args)`。blocker 用不到的参数可以默认为 `None`；tensor 本身表达不了的信息（例如 `keys_per_row`）作为额外的
   keyword-only 参数传入。
2. **只读 host 侧元信息**：shape、dtype、stride、device。blocker 从不读取 tensor 的数值，所以不会引入 GPU 同步；
   调用方只想问某个行数时，也可以传 `device="meta"` 的 tensor。
3. **便宜的检查放前面**，用 `first(...)` 组合，第一个不为 `None` 的原因就是结果。
4. 没有对应算子的加载期检查，按检查对象命名：`<thing>_layer_blocker`、`_weight_blocker`、`_config_blocker` 等。

## `prepare_<op>` 与 `Prepared` handle

需要特定布局的权重、workspace、通信器，或者一组必须预先编译的 kernel 变体的算子，提供 `prepare_<op>`。它接收
**checkpoint 布局**的权重（如果调用方手里已经有一份 preshuffle 好的权重，就直接复用，不再拷贝），把调用方可能用到的
所有变体都编译好，然后返回一个 `Prepared` 子类对象，或者不能服务的原因：

```mermaid
classDiagram
    class Prepared {
        op: str
        blocker(*args) str or None
        __call__(*args)
        try_call(*args) result or None
    }
    Prepared <|-- Mxfp8Linear
    Prepared <|-- Mxfp8GroupedGemm
    Prepared <|-- RouterTopk
    Prepared <|-- Bf16Gemm
```

handle 的 `blocker` 和 `__call__` 接收的参数与 `<op>_blocker`、`<op>` 相同；blocker 拒绝时，`try_call` 返回 `None`，
且不发射任何 kernel。例子：[`gemm/mxfp8_common/prepared.py`](../amd_kernels/gemm/mxfp8_common/prepared.py) 中的
`prepare_mxfp8_linear`，[`moe/router_topk_common/host.py`](../amd_kernels/moe/router_topk_common/host.py) 中的
`prepare_router_topk`。

## 调用方怎么用

```mermaid
sequenceDiagram
    participant C as 调用方（模型代码）
    participant E as Op entry
    participant P as Shape 包
    Note over C,E: 加载时
    C->>E: prepare_op(weight, scale, ...)
    E->>P: 转换权重布局，编译所有变体
    E-->>C: handle，或原因（打日志，走自己的路径）
    Note over C,E: 每个 step（CUDA graph capture 时分支就固定了）
    C->>E: handle.blocker(x)
    alt None
        C->>E: handle(x)
        E->>P: 运行这个 key 对应的 kernel
    else 返回原因
        C->>C: 走自己的路径（原因只打一次日志）
    end
```

```python
from amd_kernels.gemm import prepare_mxfp8_linear      # 只在功能开启时 import

handle = prepare_mxfp8_linear(weight, weight_scale)    # 加载时
if isinstance(handle, str):                            # 不能服务：打一次日志，走自己的路径
    handle = None

def linear(x):                                         # 每个 step
    if handle is not None and handle.blocker(x) is None:
        return handle(x)
    return own_linear(x)
```

调用方需要遵守的几点：

- **确认功能开启之后再 import `amd_kernels`**。大多数安装环境里没有这个包。
- **只根据 host 元信息和静态行数做决策**。在 CUDA graph 下，一个被捕获的 batch size 只走一条分支。
- **collective 算子在每个 rank 上做相同的决策**，例如按 data-parallel 组内最大的行数决定；否则运行 kernel 的 rank
  会一直等待没有运行的 rank。
- **运行时只回落，不报错**；加载时拿到原因，就对这一层关闭该功能。

vLLM 侧的集成（按模型声明的路由、`--kernel-config '{"amd_kernels": ...}'`）见 vLLM 文档：
[docs/features/amd_kernels.md](https://github.com/vllm-project/vllm/blob/main/docs/features/amd_kernels.md)。

## 新增一个 kernel

### A. 给已有算子加一个新 shape

这是最常见的情况：算子和它的入口都已经存在，只是 kernel 要支持另一个 shape。

1. **编写 shape 包** `amd_kernels/<category>/<op>_<shape>/`，遵守[kernel 规则](../README.md)：`kernel.py`（FlyDSL）、
   `host.py`（launch 和 warm-up）、`reference.py`（torch 参考实现，即契约）、`README.md`（不超过 60 行，见
   [AGENTS.md](../AGENTS.md)），并以 family 调用的名字提供函数（上面的例子里是 `clamp_silu_mul_mxfp8`）。
2. **对照 reference 写测试**，放在 `tests/<category>/<op>_<shape>/`，覆盖实际服务的 shape，包括 CUDA graph 的 padding
   行；并在 `benchmarks/<category>/<op>_<shape>/` 加一个 graph replay benchmark。
3. **在 family 的 `Routes` 表里登记 key**：

   ```python
   _ROUTES = Routes("clamp_silu_mul_mxfp8", {
       2304: "amd_kernels.activation.clamp_silu_mul_mxfp8_i2304",
       3072: "amd_kernels.activation.clamp_silu_mul_mxfp8_i3072",   # 新增
   })
   ```

4. **补充行数区间**：如果 kernel 只在部分行数下更快，把区间加进 family 的 `Rows`（与调用方原有路径做 graph replay
   对比测出）。
5. 在 [`amd_kernels/README.md`](../amd_kernels/README.md) 里为这个包**加一行说明**。

调用方不需要任何改动：下一次用新 key 调用时，就会路由到新的包。

### B. 新增一个算子

1. 按 A.1–A.2 **编写 shape 包**。
2. **创建 family** `amd_kernels/<category>/<op>_common/`：`__init__.py`（导出与 `__all__`）、`host.py`（`_ROUTES`、
   `<op>`、`<op>_blocker`、`<op>_shapes`；如果算子要绑定权重或建状态，再加 `prepare_<op>` 和一个 `Prepared` 子类），
   以及 `README.md`。
3. **在 category 的 `__init__.py` 里重新导出**：`from . import <op>_common` 和 `from .<op>_common import *`，并把它的
   `__all__` 合并进 category 的 `__all__`。
4. **跑 host-only 测试**（不需要 GPU）。这些测试会检查每个 category 是否遵守约定；同时为新入口在入口测试里补上用例：

   ```bash
   HIP_VISIBLE_DEVICES= python3 -m pytest -q tests/test_entry_convention.py \
       tests/test_op_entries.py tests/test_op_entries_prepare.py
   ```

5. **在 GPU 上跑 family 和 shape 包的测试**：`python3 -m pytest tests/<category>/<op>_<shape> -q`。

### 检查清单

- [ ] 调用方只 import `amd_kernels.<category>`；新名字都在 category 的 `__all__` 里。
- [ ] `<op>_blocker` 的参数与算子相同，只读 host 元信息。
- [ ] 实测的行数区间放在 `Rows`（或 shape 包的调优行表）里，而不是放在调用方。
- [ ] 需要绑定权重的算子有 `prepare_<op>`：编译调用方可能用到的所有变体，返回 handle 或原因。
- [ ] kernel 与它的 `reference.py` 一致；测试覆盖实际服务的 shape 和 padding 行。
- [ ] `tests/test_entry_convention.py`、`tests/test_op_entries.py`、`tests/test_op_entries_prepare.py` 通过。

## 常见问题

**为什么 blocker 的参数必须和算子一样？** 调用方把同一组参数同时传给两者，就不会出现"问的是一个调用、跑的是另一个"
的情况；约定测试会检查这一点。

**为什么行数区间放在库里？** 它们是对 kernel 的实测结果。kernel 重新调优后，区间随之更新，调用方升级版本就能用上，
不需要改代码。

**什么时候需要 `prepare_<op>`？** 当算子要读取特定布局的权重、需要 workspace 或通信器，或者有必须在服务前编译好的
变体时。无状态的算子（norm、激活函数）不需要。

**调用方拿到原因后该怎么做？** 打一次日志，然后走自己的路径。加载时拿到原因，表示 handle 不会被构造；运行时拿到
原因，只对那一次调用生效。
