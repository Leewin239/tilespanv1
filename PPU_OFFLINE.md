# TileSpan 离线迁移到真武 PPU

本包保存当前工作区的 TileSpan 源码、v7 训练清单、H100 实验记录和 PPU 首测脚本。目标机可使用已有的真武 PyTorch 训练镜像，通过 SSH 传入源码。v7 清单及 `scripts/train.sh` 记录的是 H100 基线，含原服务器的绝对路径、`nvidia-smi` 调用、NVIDIA VMM 和 multicast 等依赖。

## 从 Mac 传入 PPU 服务器

先把 `tilespan-ppu-offline-20261210.tar.gz` 放到可以 SSH 的 Mac 上。下面的 `PPU` 换成 Mac 平常使用的 SSH 别名。

```bash
scp tilespan-ppu-offline-20261210.tar.gz PPU:~/
ssh PPU
tar -xzf ~/tilespan-ppu-offline-20261210.tar.gz
cd tilespan-ppu-offline-20261210
sha256sum -c SHA256SUMS
```

如果服务器只开启了 SSH 命令执行，可以在 Mac 上用同一连接传文件。

```bash
ssh PPU 'cat > ~/tilespan-ppu-offline-20261210.tar.gz' < tilespan-ppu-offline-20261210.tar.gz
```

## 先跑两卡通信和组件二 A/B

在服务器激活已有的 PPU 训练环境。如果调度系统已分配两张可见 PPU，沿用它给出的设备配置。单节点 A/B 使用环回地址让两个进程会合，不需要连接外网。

```bash
set -o pipefail
timeout -k 15s 5m python -m torch.distributed.run \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29451 \
  --nproc-per-node=2 scripts/ppu_mlp_smoke.py \
  --backend nccl --tokens 128 --hidden 128 --ffn 256 \
  2>&1 | tee ppu-smoke.log
```

`nccl` 是示例中的 PyTorch 后端名。使用目标 PPU 镜像实际注册的后端名，具体由镜像内 PCCL 或 ACCL-P 等发行配置决定。如果端口已被占用，换一个本机空闲端口。

脚本先核对 BF16 的 AllGather、ReduceScatter 和 AllReduce。之后用相同输入对比「反向再汇集」和「反向复用前向的完整输入」，检查输出和各项梯度是否一致。计时按基线、候选、候选、基线的顺序执行，输出每轮逐步耗时、两组配对收益、跨 rank 最大的 PyTorch 分配峰值。该实验是合成输入的两卡 MLP，计时范围为前向和反向。

短测通过后，可把上面命令中的尺寸替换成 `--tokens 4096 --hidden 2048 --ffn 6144 --warmup 10 --steps 40`，检查接近 Qwen3-1.7B 的形状。如果该形状耗时较长，延长外层超时。

## 单独检查组件三需要的图重放

复用上面的两卡启动命令，在脚本参数末尾加 `--graph-probe`，将日志写到 `ppu-graph.log`。这一项单独运行，验证 AllGather、GEMM、SwiGLU 和后续 GEMM、ReduceScatter 能否分两组捕获，并在两组新输入上重放得到正确输出。它验证通信参与图捕获的可行性。

## 接入真实 Qwen Megatron

1. 用目标镜像的原生 Megatron 先跑同一模型、精度、TP+SP、token 数和批大小，确认能完成优化器更新。模型、tokenizer、Megatron checkpoint 和训练数据用 PPU 环境已有的本地副本。首轮合成 MLP 不读取这些文件。
2. 先接组件二。把「反向是否复用前向已汇集的输入」作为唯一改动，在 PPU 原生通信路径上核对损失、梯度及重复 AllGather 实际调用，测配对整步耗时和峰值显存。以同卡的原生通信版本为基线。
3. 组件三先通过图重放检查，再验证真实训练中两图捕获和重放。组件一的 H100 融合路径需要选取 PPU 可用的生产者交接和融合实现，按阶段比较输出与梯度。
4. 超节点对比统一模型、配置和预算，保留两条数据：跨卡等待与通信路径用于定位瓶颈，完整优化器步用于判断最终效果。

如果首测报错，带回 `ppu-smoke.log`，以及执行过图检查时的 `ppu-graph.log`。日志包含 PyTorch 版本、设备名及探测到的框架版本。原生 Megatron 如果未正常引导，再记录镜像已有训练入口报在哪个模块或算子。

平台资料见 [SAIL 软件栈](https://help.aliyun.com/zh/document_detail/3175804.html) 和 [SDK 互联加速库](https://help.aliyun.com/zh/document_detail/3030339.html)。
