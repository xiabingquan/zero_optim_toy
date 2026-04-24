# zero_optim_toy

从零手写的最小化 ZeRO Stage 1（分布式 Optimizer）实现，用于教学目的。

[English](README.md)

## 架构

三层设计，对应真实分布式 Optimizer 的核心分层：

```
Buffer  →  DDP  →  Distributed Optimizer
```

| 层 | 文件 | 职责 |
|---|---|---|
| **Buffer** | `buffer.py` | 扁平化连续存储，padding，shard view，all-gather / reduce-scatter |
| **DDP** | `ddp.py` | 参数/梯度 buffer 创建，重映射 `.data` 和 `.main_grad`，梯度与参数同步 |
| **Distributed Optimizer** | `distributed_optimizer.py` | 在 1/N 的 fp32 shard 上做 Adam，更新后 downcast 写回 bf16 |

### ZeRO-1 切分什么

只切分 optimizer state（fp32 主参数副本 + Adam m/v）。每个 rank 保留完整的 bf16 模型参数和梯度——不需要 forward/backward hook。

### 训练 step

```
forward           使用 param_buffer 中的完整 bf16 参数
backward          梯度写入 param.grad
sync_grads()      拷贝 param.grad → grad_buffer，reduce-scatter(SUM)
optimizer.step()  grad shard bf16→fp32，Adam，fp32→bf16 写回，all-gather
```

### 混合精度数据流

```
grad_buffer (bf16, 完整)
  → reduce-scatter → grad shard (bf16, P/N)
  → float() → shard_fp32.grad (fp32, P/N)
  → Adam.step() → shard_fp32 (fp32, P/N)
  → bfloat16() → param_buffer shard (bf16, P/N)
  → all-gather → param_buffer (bf16, 完整)
```

## 文件结构

```
model.py                  简单多层 MLP（测试用模型）
buffer.py                 Buffer（连续存储 + shard view）
ddp.py                    DistributedDataParallel（参数/梯度重映射 + 同步）
distributed_optimizer.py  DistributedOptimizer（fp32 Adam）
test_zero.py              多步训练正确性测试
profile_memory.py         GPU 显存 profiling（baseline vs ZeRO-1）
DESIGN.md                 详细设计文档
```

## 运行测试

需要多张 CUDA GPU 和 nccl 后端：

```bash
# 全部测试
python -m pytest test_zero.py -v

# 单个测试
python -m pytest test_zero.py::TestZeROTraining::test_multi_step_2gpu -v

# 或直接运行
python test_zero.py
```

测试验证 ZeRO-1 训练与单进程 reference 训练在相同精度路径下产出 **bit-exact 一致** 的参数。

## 依赖

- Python >= 3.8
- PyTorch >= 2.1
- 多张 CUDA GPU
