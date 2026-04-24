# 分布式 Optimizer (ZeRO-1) 设计文档

## 1. 基本信息

### 概述

分布式 Optimizer（ZeRO Stage 1）将 data-parallel group 内 N 个完全相同的 optimizer 合并为一个，每个 rank 只持有 1/N 的 optimizer state（fp32 主参数副本、Adam 的 first/second moment）。参数更新后，各 rank 通过 all-gather 交换更新结果，恢复完整参数。

### 优势

以 bf16 模型、Adam 优化器、P 个参数元素为例：

| 内存项 | 普通 DDP (每个 rank) | 分布式 Optimizer (每个 rank) |
|---|---|---|
| fp32 主参数副本 | 4P bytes | 4P / N bytes |
| Adam m (first moment) | 4P bytes | 4P / N bytes |
| Adam v (second moment) | 4P bytes | 4P / N bytes |
| **optimizer state 小计** | **12P bytes** | **12P / N bytes** |

N=8 时，optimizer state 从 12P 降到 1.5P。

模型参数（bf16）和梯度 buffer 不变，每个 rank 仍持有完整副本。

### 通信量变化

| 操作 | 普通 DDP | 分布式 Optimizer |
|---|---|---|
| 梯度同步 | all-reduce (~2P) | reduce-scatter (~P) |
| 参数广播 | 无 | all-gather (~P) |
| **总计** | **~2P** | **~2P** |

总通信量不变，但分布式 Optimizer 需要额外一轮 all-gather 通信。

### 适用范围

- 仅适用于 element-wise 的 optimizer（Adam、SGD 等），因为每个 rank 独立更新自己的 shard 即可得到与完整更新相同的结果。
- 不适用于需要全局参数信息的 optimizer（如 Muon、LAMB 中的全局 norm），除非额外引入通信。

### 局限性

- 不节省参数和梯度的显存（这是 ZeRO Stage 2/3 的工作）。
- 增加了一轮 all-gather 通信延迟（可通过与 forward 重叠来隐藏）。

---

## 2. 基本实现思路

### 切分依据

在 data-parallel（含 context-parallel）group 内，所有 rank 的模型参数相同，optimizer 内容完全一致。N 份相同的 optimizer 保留 1 份即可，切分为 N 个 shard，每个 rank 只维护一个 shard。

### 通信模式变化

普通 DDP 中，每个 rank 需要完整的 reduced gradient 来更新完整参数：
```
backward → 梯度 all-reduce → optimizer.step()
```

分布式 Optimizer 中，每个 rank 只需要 reduced gradient 的 1/N 来更新自己的 shard：
```
backward → 梯度 reduce-scatter → optimizer.step(shard) → 参数 all-gather
```

reduce-scatter = reduce + scatter，一次通信完成归约和分发。每个 rank 只拿到自己负责的那段 reduced gradient，正好是 optimizer shard 需要的部分。

### 进程组

从 optimizer 视角看，固定 (tp_rank, pp_rank)，(dp_rank, cp_rank) 构成一组完全相同的 optimizer。因此分布式 optimizer 的通信组是 **dp-cp 组**（或其子集）。

简单场景（`num_optimizer_instances=1`）：整个 dp-cp 组就是一个完整 optimizer 的切分域。

冗余场景（`num_optimizer_instances>1`）：dp-cp 组被进一步分为：
- **intra 组**：单个完整 optimizer 内部的 rank，用于 reduce-scatter 和 all-gather
- **inter 组**：不同 optimizer 实例之间同位 rank，用于跨实例同步

---

## 3. 核心实现

### 抽象层级

三层架构：**Buffer → DDP → 分布式 Optimizer**，各层职责清晰，通过接口交互。

#### Buffer 层

**职责：** 管理连续内存，提供 shard 级别的读写和通信接口。

**为什么需要 buffer：** 模型参数和梯度在内存中是分散的，每个参数独立分配。如果逐参数通信，通信调用次数与参数数量成正比，kernel launch 开销巨大。将参数和梯度重映射到连续 buffer 后，一次通信调用即可覆盖整个 buffer，大幅减少通信次数。

**Buffer 管理的数据：** buffer 映射的是实际参与 forward 和 backward 的低精度模型参数及其梯度（如 bf16），而非 optimizer 内部的 fp32 主参数副本及其梯度。fp32 主参数由分布式 Optimizer 层自行管理。

具体功能：
1. 接收上层（DDP）传入的参数列表及其 param_dtype 和 grad_dtype，创建对应的连续 buffer
   - 梯度 buffer：始终创建（梯度通信是 DDP 的基本需求）
   - 参数 buffer：仅在开启分布式 optimizer 时创建。普通 DDP 下参数无需通信（各 rank 独立更新完整参数），因此不需要参数 buffer
2. 将模型参数的 `.data` 和 `.main_grad` 重映射到 buffer 中对应位置的 view
3. 记录每个参数在 buffer 中的位置、当前 rank 负责的 shard 范围
4. **提供通信接口：**
   
   - `reduce_scatter_grads()`：在 dp-cp group 内对梯度做 reduce-scatter
   - `allgather_params()`：在 dp-cp group 内对参数做 all-gather
   - `get_grad_shard(param)`：读取当前 rank 的 reduced gradient shard
   - `write_param_shard(param, data)`：写入当前 rank 更新后的参数 shard

   **关于分片与参数边界：** buffer 按连续内存均分给 N 个 rank，分片边界不尊重参数边界——一个参数可能被切成两半分属两个 rank。这样做的好处是每个 shard 大小严格相等，reduce-scatter / all-gather 直接操作均匀切片，无需 padding。代价是 optimizer 需要处理参数片段。

#### DDP 层

**职责：** 按参数类型和精度对参数分组，为每组创建 buffer，提供统一的梯度同步和参数同步接口。

具体功能：
1. 根据参数类型和精度分组，为每组调用 Buffer 层创建对应的 buffer。典型分组示例：

   | 参数类型 | 精度 | 示例参数 |
   |---|---|---|
   | dense | bf16 | Attention/FFN 的 linear 权重 |
   | dense | fp32 | RMSNorm 的 weight（部分实现为 fp32） |
   | MoE | bf16 | Expert FFN 的 linear 权重 |
   | MoE | fp32 | Router 的权重 |

2. 提供梯度同步接口：在 backward 全部完成后，统一调用各 buffer 的通信接口完成梯度同步。在不开启通信-计算重叠优化时，无需注册 hook 函数，只需在 backward 结束后显式调用即可
3. **提供接口给 optimizer：**
   
   - 梯度同步（reduce-scatter 或 all-reduce，取决于是否开启分布式 optimizer）
   - 参数同步（all-gather，仅分布式 optimizer 需要）
   - 梯度 shard 读取、参数 shard 写入（转发 buffer 层的接口）

   Optimizer 通过 DDP 提供的接口间接操作 buffer，不直接接触 buffer 内部结构。

#### 分布式 Optimizer 层

**职责：** 管理 optimizer state 的创建和更新，协调梯度/参数在低精度与高精度之间的转换。

具体功能：
1. 为当前 rank 拥有的参数 shard 创建 fp32 主副本和 optimizer state（仅 1/N 大小）
2. 替换底层 Adam 的 param_groups 为 shard 版本。之所以需要"替换"而非直接创建，是因为 DDP 层持有的模型参数始终是完整的，创建 Adam 时传入的也是完整参数列表。但分布式 Optimizer 只需要其中 1/N 的参数 shard，因此需要在 Adam 创建后将其 param_groups 中的完整参数替换为对应的 fp32 shard，使 Adam 在后续 step 中仅更新当前 rank 负责的部分
3. 每个 training step 中协调以下流程：
   - 梯度拷贝：低精度 grad shard → fp32 主副本的 `.grad`
   - 更新参数：调用底层 Adam 更新 fp32 主副本 shard
   - 参数写回：fp32 主副本 shard → 低精度 param buffer shard
   - 参数同步：触发并完成参数 all-gather

### 执行流程

#### 初始化

```
1. DDP 创建 buffer
   ├─ 按 (参数类型, 精度) 分组，调用 Buffer 层创建梯度 buffer（和参数 buffer）
   ├─ 将 param.data 和 param.main_grad 重映射到 buffer view
   └─ 计算每个 rank 拥有的 shard 范围

2. 创建底层 Adam
   └─ 传入完整参数的 param_groups（此时 Adam 持有全量参数）

3. 分布式 Optimizer 初始化
   ├─ 通过 DDP 获取每个参数在当前 rank 的 shard 信息
   ├─ 为每个参数 shard 创建 fp32 主副本：
   │     shard_main_param = model_param.view(-1)[shard_start:shard_end].clone().float()
   ├─ 将 Adam 的 param_groups 从完整参数替换为 fp32 shard 版本
   └─ Adam 从此只感知 1/N 大小的 fp32 shard，对分布式完全无感
```

#### 训练 Step

```
Forward
  └─ 使用 param buffer 中的完整低精度参数

Backward
  └─ 梯度写入 param.main_grad（即 grad buffer 的 view）

梯度同步（DDP 负责）
  └─ reduce_scatter_grads(): 各 rank 获得 grad buffer 的 1/N reduced shard

Optimizer Step（分布式 Optimizer 负责）
  ├─ 1. 梯度拷贝（低精度 → 高精度）
  │     通过 DDP 接口读取 reduced grad shard
  │     shard_main_param.grad = grad_shard.float()	// shard_main_param即实际参与Adam更新的参数
  │
  ├─ 2. [unscale + NaN 检查 + gradient clipping] // 可选
  │
  ├─ 3. Adam.step()
  │     更新 fp32 主副本 shard（仅 1/N 大小，本地计算）
  │
  ├─ 4. 参数写回（高精度 → 低精度）
  │     通过 DDP 接口将 fp32 shard 写入 param buffer 对应位置
  │     write_param_shard(param, shard_main_param.to(bf16))
  │
  └─ 5. 参数同步
        通过 DDP 接口触发 allgather_params()
        各 rank 的 param buffer 恢复为完整参数

下一个 Forward
  └─ 使用更新后的完整参数
```

### 数据精度流

```
                           grad buffer (bf16)
                                │
                          reduce-scatter
                                │
                           grad shard (bf16, 1/N)
                                │
                           .float() 转换
                                │
                    shard_main_param.grad (fp32, 1/N)
                                │
                           Adam.step()
                                │
                    shard_main_param (fp32, 1/N)
                                │
                           .to(bf16) 转换
                                │
                      param buffer shard (bf16, 1/N)
                                │
                           all-gather
                                │
                      param buffer (bf16, 完整)
```

---

## 4. 拓展实现

以下为可选优化，不影响核心功能的正确性。

### 通信-计算重叠

- **梯度 reduce-scatter 与 backward 重叠：** 将参数分为多个 bucket，每个 bucket 的梯度 ready 后立即启动 reduce-scatter，无需等全部 backward 完成。通过 backward post-hook 触发。
- **参数 all-gather 与 forward 重叠：** optimizer step 后异步启动第一个 bucket 的 all-gather，每层 forward 之前通过 pre-hook wait 当前层的 all-gather 完成并 dispatch 下一个，形成流水线。

### Bucket 分组

将 buffer 进一步拆分为多个 bucket，每个 bucket 独立通信。优势：
- 更细粒度的通信-计算重叠
- 减少单次通信的延迟

可选的 bucket group 策略：
- 每个 bucket 独立通信（默认）
- 多个小 bucket 合并为一个 group（减少通信 kernel 数量）

### Buffer Padding 与对齐

- 对齐到 dp_world_size 的倍数（reduce-scatter 需要均匀切分）
- 对齐到 128 字节边界（cuBLAS/NCCL 性能优化）
- 对齐到 2^16（大规模 DP 下 NCCL ring 算法带宽优化）

### Checkpoint 保存与加载

核心挑战：optimizer state 分布在不同 rank 上，保存/加载需要处理分片。

常见策略：
- **gather to rank 0：** 将所有 shard gather 到 DP rank 0 保存为完整 state
- **fully sharded save：** 每个 rank 直接保存自己的 shard，并行 I/O

### 梯度健康监控

- 梯度 NaN/Inf 检查
- 梯度 norm 裁剪（gradient clipping）
- 梯度/参数 norm 监控与日志
- Loss scaling（fp16 训练防止梯度下溢）

### FP8 量化感知

部分参数使用 FP8 精度进行 forward/backward，需要额外的量化/反量化步骤：
- fp8 参数需要 fp8 → fp32 → optimizer → fp32 → fp8 的转换链路
- fp8 和非 fp8 参数在不同 buffer 中管理

---

## 5. 拓展思考

### `num_optimizer_instances` 参数的取舍

Megatron 支持 `num_optimizer_instances > 1`（记为 K），即在 dp-cp 组内保留 K 份冗余的 optimizer 实例，每个实例只覆盖 dp-cp 组的一个子集（intra 组，大小 N/K）。

**通信量分析：**

设 dp-cp 组大小为 N，参数总量为 P。

| 操作 | K=1（无冗余） | K>1（有冗余） |
|---|---|---|
| 梯度归约 | reduce-scatter, ~P | reduce-scatter (intra) + all-reduce (inter), ~P + 2P/N×(K-1) |
| 参数同步 | all-gather, ~P | all-gather (intra), ~P×(N/K-1)/(N/K) |
| **总计** | **~2P** | **> 2P** |

K=1 时梯度归约和参数同步各自用单次集合通信完成。K>1 时，梯度归约被拆成两步：先 intra 组内 reduce-scatter，再 inter 组间 all-reduce。reduce-scatter 的通信量因 intra 组更小而减少，但多出的 inter 组 all-reduce 完全抵消了这一节省。参数 all-gather 的通信量因 intra 组更小而略有减少，但**总通信量仍大于 K=1**。

**在均匀带宽拓扑下没有优势。** 总通信量更大，且实现复杂度显著增加（需要维护 intra/inter 两套进程组和两阶段通信）。

**在异构带宽拓扑下可能有优势。** 当 dp-cp 组跨越不同带宽层级时（如 cp 组节点内走 NVLink，dp 组跨节点走网络），K>1 可以将大量通信限定在高带宽的 intra 组内，仅让少量通信走慢链路。

以 N=8, dp=4（跨节点，慢链路），cp=2（节点内，快链路），K=dp=4 为例：

| 操作 | K=1 慢链路数据量 | K=4 慢链路数据量 |
|---|---|---|
| 梯度归约 | ~P | ~6P/8（仅 inter all-reduce 走慢链路） |
| 参数同步 | ~P | 0（intra all-gather 全在快链路） |
| **慢链路总计** | **~2P** | **~6P/8** |

慢链路数据量减少约 62.5%。快链路上增加的通信量（intra 的 reduce-scatter 和 all-gather）在 NVLink 级别带宽下几乎可忽略，整体训练速度可能显著提升。

> 6P/8是怎么来的：
>
>  inter all-reduce 的参数：                                                                                  
>
> - 参与 rank 数：K = 4                                                                                    
>
> - 每个 rank 上的数据量：intra reduce-scatter 之后每个 rank 持有 P / (N/K) = P/2                                                       
>
> - ring all-reduce 通信量公式：2 × (K-1)/K × 数据量 
>
>  代入： 2 × (4-1)/4 × P/2 = 2 × 3/4 × P/2 = 3P/4 = 6P/8 

不过需要注意，NCCL 内部对跨节点的大通信组通常会**自动使用 hierarchical algorithm**（先节点内 reduce，再跨节点通信，最后节点内 broadcast），效果与手动拆分类似。因此即使 K=1，NCCL 的实际行为可能已经近似于 K>1 的两阶段通信。手动拆分（K>1）的边际收益取决于 NCCL 自动优化是否足够好。

**其他代价：**
- 实现复杂度显著增加：需要维护 intra/inter 两套进程组，梯度归约需要两阶段通信，且两阶段之间存在同步依赖
- Checkpoint 保存/加载更复杂：不同 optimizer 实例之间的 state 需要额外对齐

**结论：** 在均匀拓扑下 K=1 是最优选择；在异构拓扑下 K>1 理论上有收益，但 NCCL 的 hierarchical algorithm 通常已自动实现类似效果，手动拆分的边际收益有限。建议默认不使用，仅在异构拓扑下且验证 NCCL 自动优化不足时考虑。
