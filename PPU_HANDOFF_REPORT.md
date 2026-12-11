# TileSpan 实验报告与真武 PPU 交接

2026 年 12 月 11 日 · 面向负责接手真武 PPU 训练、性能分析和论文实验的同学

> **资料路径**　报告中的项目相对路径，按原项目目录查找。当前源码、v7 清单和结果可在[离线包](https://github.com/Leewin239/tilespanv1/blob/main/tilespan-ppu-offline-20261210.tar.gz)解压后查阅。早期实验存档请查原项目工作区。

## 1. 现在能复用什么

TileSpan 的共同对象是**训练中间值从生产到最后一次读取的生命周期**。组件一决定数据何时可以交给下游、是否需要单独复制。组件二决定数据用完前向后是否还要留给反向。组件三在同样的数据依赖和显存约束下，比较不同的任务提交与重叠方案，选择能缩短完整训练步的方案。

在 H100 上，我们已用统一的 Qwen3-1.7B Megatron 入口验证 v7。三个组件分别移除时都有可测的增量收益，三组件联合相对上游原版的完整训练步耗时下降 **16.23% 和 17.94%**。组件三用于选择候选的两组对照均为正，额外独立训练复测仍待完成。12 月 11 日只读检查服务器时，尚未找到该复测的训练记录。PPU 端现有的是离线源码包和首测脚本，项目记录中还没有 PPU 真机性能数据。见 v7 审计（`results/three_components/v7/raw_goal_audit_20261210.json`）与首测脚本（`scripts/ppu_mlp_smoke.py`）。

**PPU 接手顺序**是先跑通真武原生方案，再把 TileScale 原版适配成同机基线，然后在这套基线上打开 TileSpan 三个组件。先复现最容易解释的组件二输入复用，再根据 PPU 时间线决定优先做分块交接、去掉重复通信，还是调整发射与并发资源。H100 数字提供先验和复现参照。

## 2. 项目起点、技术路线与对照方案

### 2.1 最初目标和技术基线

项目最初的主要目标是**把基于 TileLang 的分布式算通融合能力适配到真武 PPU**，让 AG+GEMM、GEMM+RS、GEMM+AR 这三条路径在真实 Qwen Megatron 训练里可用，并在实机上找到还有优化空间的地方。

**TileLang 是编写和编译算子的技术底座，TileScale 是本项目的实现与性能基线，TileSpan 是沿着 TileScale 路径做的训练优化。** 项目前期先在已有 H100 环境跑通 TileScale 原版和真实训练，建立正确性与性能参照，再研究数据交接、跨前后向保留和执行计划选择。H100 v7 的联合结果以 TileScale 上游原版为参考。真武 PPU 上也要保留一条同机、同工作负载的 TileScale 适配基线，才能把平台适配本身和 TileSpan 的新增收益分别量出来。

### 2.2 真武 PPU 上的三组正式对照

| 方案 | 运行什么 | 比较回答什么 |
| --- | --- | --- |
| **原 PPU 解决方案** | 目标镜像提供的原生 Qwen Megatron 路径，使用镜像自带的计算库、PCCL/ACCL-P 等通信库和已验证的成熟优化。 | 给出 PPU 现有方案的性能，判断 TileSpan 最后有没有实际部署价值。 |
| **TileScale 解决方案** | 锁定 TileScale 上游版本，把三条原版路径适配到 PPU，保留原版算法和数据流。按需替换硬件专用原语，并单列必要的适配改动。关闭 TileSpan 三组件。 | 和原 PPU 方案比较，量出 TileScale 基础实现迁移后的表现。也是衡量 TileSpan 增量的主要基线。 |
| **TileSpan 优化后解决方案** | 从同一份 PPU TileScale 适配版出发，启用 TileSpan 的数据交接、前后向保留和执行计划选择。 | 和 TileScale 适配版比较，量出本项目的增量收益。和原 PPU 方案比较，量出面向实际训练的端到端收益。 |

三组使用同一真武型号、同一组卡、同一模型与 checkpoint、同一批量/精度/并行配置及数据。TileScale 和 TileSpan 尽量复用同一套 PPU 基础后端与适配提交，逐项记录影响比较的差异。两条主结果分别报告 **TileSpan 对 TileScale 适配版**和 **TileSpan 对原 PPU 方案**。三个组件的消融围绕同一个 TileSpan 联合候选逐一关闭，用于解释增量来自哪里。TileScale 适配版只有跑通完整训练并通过正确性校验，才有可报告的同机结果。在此之前，若某条 PPU 原语阻塞适配，就记录该路径和失败证据。

### 2.3 关键阶段

| 阶段 | 当时做了什么 | 当前结论和去留 |
| --- | --- | --- |
| 早期 TileLang 算子探索 | 为 PPU 适配准备可验证的基线，在 H100 上比较 TileScale 原版 specialized 路径和来自 DCU 的融合调度思路，试过通信布局、远端累加、写回、CTA 配置，并进入 Qwen3-0.6B 四卡真实训练验证。 | 早期技术切入点是让计算与通信以消费者可用的布局交接。部分 DCU 路径直接迁移后优势消失，硬件原语和传输成本会改变选择。CTA 参数调优单列。见历史聊天「算子融合与布局优化（港中文服务器8台H100）」。 |
| 11 月冻结版 `v0.1.0` | 整理 AG、RS、AR 三条训练路径及八种配置，冻结 Qwen3-1.7B TP2+SP 的长测。AG 调整通信与延迟 TMA 写回。RS 调整 tile、local-first 与初始化。AR 调整归约粒度、消费视图和残差归一化。反向还引入数据保留和打包实现。 | 这套消融回答「启用哪几条训练路径」，每条路径可能同时改 kernel 和训练调用。见 CHANGELOG（`CHANGELOG.md`）、冻结数据（`results/long201.json`）和性能汇总（`results/PERFORMANCE_SUMMARY_ZH.md`）。 |
| TileSpan 统一依赖原型 | 把不同算通模式表成分片、张量版本、读写区域、归约贡献者和消费事件。实现按 tile 推导依赖、生成候选和公平计时。把独立算子优胜候选接进真实训练。 | 初次接入完整 Qwen 两组整步收益约 0% 和 1.18%，暴露了单算子选优与训练整步之间的差异。见历史聊天「11.23 三次对话」和 README 的组件一训练验证（`README.md`）。 |
| 交接协议、生成与启动器探索 | 试过累积就绪计数、屏障复用、RS 清零前移、拥有者初始化、生成列分块程序，以及三算子共用静态发射描述符。 | 闭环对照显示，生命周期组合的三个调用区域合计下降 3.61%–4.71%，整步只降 0.36%–0.77%。部分屏障删除短测通过、长测停滞。RS 两个原型短期筛查未显示可靠收益。静态发射路径通过数值检查，整步变慢 3.68%–4.24%，保留普通发射。见 组件一实验记录（`results/tilespan_component1`）和 README 静态发射章节（`README.md`）。 |
| v2–v3 | 用同一候选做移除单组件的真实训练对照。引入投影结果视图直接交接，探索反向通信重叠。 | v2 的联合独立对照下降 12.77% 和 11.09%，C1 与 C3 的个别配对持平或变慢。v3 仅投影别名的 C1 对照下降 1.33% 和 0.07%，第二组幅度很小。见 v2 审计（`results/three_components/goal_audit_round1.json`）和 v3 消融（`results/three_components/v3/long201/c1_alias_only.json`）。 |
| v4–v5 | 扩展到残差加法与 RMSNorm 融合。调整反向调度，保留整块权重梯度 GEMM 并可让输入梯度 RS 与权重梯度计算重叠。 | v4 的 C3 两组点估计为 1.80% 和 0.14%，第二组置信下界低于 1，选择器回退。v4 的 1001 步尝试未通过损失轨迹审计。v5 的反向候选仍未通过选择规则。见 v4 审计（`results/three_components/v4/goal_audit201.json`）、长测诊断（`results/three_components/v4/long1001_diagnosis/loss_diagnosis.json`）和 v5 选择记录（`results/three_components/v5/selection/selection.json`）。 |
| v6–v7 | 改为捕获两个 MLP 前向任务组。v6 的额外复核发生过首次图检查停滞。v7 在原生参考、图捕获和预热的边界加入设备排空、TP 同步和阶段日志。 | v7 联合与三项消融通过原始日志审计。同一候选清单用于所有对照。当前可确认的是这些固定形状、单微批与两卡实验，额外独立 C3 复测仍未完成。见 `results/three_components/v6`、`results/three_components/v7`。 |
| PPU 交接 | 将当前工作区源码、v7 配置和首测程序整理为离线包，通过 Mac 转入服务器。 | 首测的两进程 CPU 路径已跑通。PPU 集合通信、图重放和全量训练待真机验证。见[已上传离线包](https://github.com/Leewin239/tilespanv1/blob/main/tilespan-ppu-offline-20261210.tar.gz)。 |

冻结版测过的三条路径是 **AG+GEMM、GEMM+RS、GEMM+AR**。v7 的三个组件是**交接、保留、调度选择**。同一个组件可能改变两条以上路径，三条路径的收益和三组件的收益属于两套对照。

## 3. 三个组件与统一实现

### 3.1 用一个线性层例子理解

Qwen 的 MLP 在序列并行下，各卡先持有一部分输入行。前向用 AllGather 拼出需要的输入，做上投影和 SwiGLU，再做下投影及 ReduceScatter。反向算上投影权重梯度时，还得读取前向用过的完整输入。Attention 输出投影另走 GEMM+AllReduce，归约结果直接进入残差加法及下一段归一化。

```text
前向 MLP     本地输入 → AllGather → FC1 → SwiGLU → FC2 → ReduceScatter → 输出
                           │         │       │
反向读者                   └─ dW1    └─ SwiGLU backward
                                             └─ dW2

注意力输出   GEMM + AllReduce → 投影结果视图 → 残差加法 + RMSNorm → 下游 MLP
```

统一分析记录每个任务读写哪张卡、哪个存储、哪个逻辑版本、哪些区域。读写相交时建立生产到消费的依赖。归约的读取要等对应区域的必要贡献者都到齐。共享存储写入新版本前，要等上一版本前向和反向的最后一个读者。运行时还需要遵守目标设备的通知、可见性和缓冲复用契约。由此可以为同一个值比较直接交付、留存、重建及分组调度。见 `src/tilescale_threeops/dataflow.py`、`src/tilescale_threeops/tensor_graph.py`、`src/tilescale_threeops/qwen_graph.py`。

### 3.2 组件一　通信与等待计划生成器

**设计**是为每个消费者找真实的前驱。不同 token 行能独立计算、且所需权重已就绪时，先到齐的输入块可以先算。必要贡献者尚未就绪的输出块继续等待。对于本地交接，读写和版本检查可以证明特定复制可省、相邻操作可融合，以及共享缓冲何时可以复用。

**v7 实际打开的两个开关**是 `alias_outputs=["ar"]` 和 `fuse_residual_norm=true`。注意力投影使用 AR 本地结果视图，下游立即消费。残差和归一化融合仍返回合并残差及归一化输入，保留后续及反向所需的数据。v7 这一行消融合在一起评价二者，前向跨卡分块早启动是后续研究点，早期依赖和 tile 程序原型另有证据。见 `src/tilescale_threeops/runtime.py`、`src/tilescale_threeops/megatron.py`、`src/tilescale_threeops/kernels/residual_norm.py`、`src/tilescale_threeops/consumer_planning.py`、`src/tilescale_threeops/graph_rewrites.py`。

### 3.3 组件二　前后向感知规划器

**设计**是把前向值与反向读者对应起来，在每卡显存预算内枚举保留与重建组合。已支持的值包括 `gathered_input`、`gate_up` 和 `activation`。完整输入给 FC1 权重梯度用，gate/up 给 SwiGLU 反向用，激活给 FC2 权重梯度用。每个保留决定延长值的生存期，实际代价会受到同时活跃的层、缓冲分配和重放池影响。

**v7 实际启用**三个值一起保留。运行时为需要保留的值安排存储，反向直接读取完整输入并走打包 SwiGLU 反向。全部关闭保留后要重新做对应输入汇集和前向局部计算，走对应的重建路径。因此 v7 的 C2 收益是整组保留和配套反向的收益。PPU 首测只隔离其中一项，即反向复用已汇集的输入。见 `src/tilescale_threeops/buffer_planning.py`、`MLPFunction`（`src/tilescale_threeops/autograd.py`）、`src/tilescale_threeops/kernels/activation.py`。

### 3.4 组件三　算通计划选择器

**设计**是比较合法的候选执行安排，包括常规逐项提交、反向重叠和前向分组。在同卡真实训练里比较完整优化器步时间和峰值显存，收益证据不足或超预算时保留基线。

**v7 实际比较** `forward_graph=false` 和 `true`，两边均保留组件一、二，反向重叠关闭。候选把每层 MLP 录成两组。第一组包含权重转置处理、AG+GEMM 及 SwiGLU，第二组包含 GEMM+RS 及残差加法。重放前把变化的输入复制到固定槽位，按依赖顺序重放。使用形状、步幅、类型、设备和固定权重地址守卫，复用原有矩阵和通信 kernel。当前证据来自这两组与常规发射的对照，单图、双图及全步图之间的优劣另需实验。见 `src/tilescale_threeops/forward_graph.py`、`src/tilescale_threeops/autograd.py`、直接选择入口（`scripts/select_direct_training_plan.py`）。

### 3.5 接手时优先看的代码

| 环节 | 入口 | 现在负责什么 |
| --- | --- | --- |
| 图构造与合法性 | `src/tilescale_threeops/qwen_graph.py`、`src/tilescale_threeops/tensor_graph.py`、`src/tilescale_threeops/dataflow.py` | 根据已知 Qwen 结构构造图，推导区域依赖、归约贡献、存储复用约束。当前前端仍由手写语义描述。 |
| C1 交接原型 | `src/tilescale_threeops/dependency.py`、`src/tilescale_threeops/readiness.py`、`src/tilescale_threeops/tile_synthesis.py` | AG 行区间求交、计数和发布契约、受限 TileLang 程序生成，部分研究路径与 v7 实际启用路径分开。 |
| 统一清单与候选 | `scripts/prepare_three_component_plans.py`、`src/tilescale_threeops/training_plan.py`、`src/tilescale_threeops/plan_selection.py` | 组合合法保留及调度方案，绑定三个算通实现。静态保留预算与实测训练显存分开。当前只在有限候选中选择。 |
| 真实 Qwen 接入 | `scripts/train.sh`、`src/tilescale_threeops/train.py`、`src/tilescale_threeops/megatron.py`、`src/tilescale_threeops/runtime.py`、`src/tilescale_threeops/autograd.py` | 加载模型，在 28 层绑定 MLP、Attention 输出投影以及残差消费。安装前后向代码并逐层做参考校验。现有适配器针对 H100 的固定形状。 |
| 实验与审计 | `scripts/run_qwen_component_suite.py`、`scripts/run_dependency_smoke.py`、`src/tilescale_threeops/megatron_results.py`、`scripts/audit_three_component_goal.py` | 四轮对照、记录源码和清单、检查占用及训练正确性、重算整步结果。独立 C3 复测检查入口已接好。 |
| PPU 首测 | `scripts/ppu_mlp_smoke.py`、[原离线手册](PPU_OFFLINE.md) | 用目标镜像的 PyTorch 测三种集合通信、输入复用 A/B 与两组图重放。首测采用合成数据。 |

H100 v7 的实际候选与本地重新生成的全保留、前向分组配置运行参数一致。`plans={}`、`programs={}` 表明该计划仍绑定上游三个原版 TileScale 算通 kernel，收益来自三个组件对训练路径的安排。现有实现支持固定的 Qwen TP2+SP、BF16、4096 tokens、单微批次环境。完整 Megatron/Transformer Engine 图的自动提取、跨设备通用代码生成和全局最优选择仍是研究目标。见 候选清单（`results/three_components/v6/plans/joint_forward_graph.json`）、README（`README.md`）。

## 4. 实验环境、对照与性能

### 4.1 环境及统计口径

| 项目 | 当前 v7 实验 |
| --- | --- |
| 硬件 | 同一节点的两张 H100 80 GB，NVLink/NVSwitch，按每项对照固定卡对 |
| 模型和框架 | Qwen3-1.7B，共 28 层，Pai-Megatron-Patch、Transformer Engine、TileScale/TileLang |
| 并行与数据 | TP2+SP、BF16，4096 tokens，微批量与全局批量均为 1，OpenWebMath 本地 Megatron MMAP 数据，完整优化器更新 |
| 基线 | 联合对照绑定三个上游原版 specialized kernel，关闭三组件。三项消融分别从同一个联合候选关掉一个组件。v7 记录的物理网格为三个主算子 132 CTA |
| 对照法 | 每项四轮，每轮 201 步，顺序为 A、B、B、A。去掉各轮前 20 步，每组保留 181 个配对。分别对第一、第二轮和第四、第三轮按同一步号配对 |
| 指标 | 完整优化器步 ms，包括前向、反向、优化器更新。另测模型前后向、层 14 AG/RS/AR 区域，以及各 rank 最大的 PyTorch 分配和预留峰值 |
| 正确性与审计 | 逐层核对输出和梯度，核对损失、跳步、NaN、图换输入后是否实际重放及调用次数。分析同时校验清单哈希、源码和进程状态 |

每组用相同步号的参考步时间除以候选步时间，取中位加速比 `S`，耗时下降为 `100 × (1 − 1/S)`。下面还列了每轮耗时的中位数，两种统计量使用不同的汇总顺序。两组结果分别对应两次实际配对，置信下界单列。上游 TileScale 与历史 Pai-Megatron-Patch 提交见 `results/provenance.json`。复跑时还要记录机器上的 PyTorch、编译器和通信库版本。

### 4.2 v7 完整优化器步

| 对照项 | 配对 | 参考中位数 ms | 候选中位数 ms | 配对耗时下降 | 候选较快步数 |
| --- | --- | ---: | ---: | ---: | ---: |
| C1 关闭投影视图与残差归一化融合 | A1 / B1 | 131.7 | 127.5 | **3.13%** | 161 / 181 |
| C1 同上 | A2 / B2 | 129.9 | 127.8 | **1.70%** | 156 / 181 |
| C2 关闭中间值保留及配套反向路径 | A1 / B1 | 147.8 | 128.1 | **13.43%** | 172 / 181 |
| C2 同上 | A2 / B2 | 149.8 | 127.0 | **14.92%** | 177 / 181 |
| C3 关闭前向任务分组 | A1 / B1 | 139.0 | 131.7 | **4.89%** | 171 / 181 |
| C3 同上 | A2 / B2 | 137.6 | 131.5 | **4.30%** | 169 / 181 |
| **三组件联合对上游原版** | A1 / B1 | 160.8 | 134.1 | **16.23%** | 181 / 181 |
| **三组件联合对上游原版** | A2 / B2 | 157.0 | 128.8 | **17.94%** | 181 / 181 |

每项有自己的实测参考，三项边际收益不能相加。C3 的主要变化出现在前向，模型前向中位数两组约为 **54.06→48.34 ms** 和 **53.85→48.07 ms**。这是进一步查 CPU 提交和设备空档的线索。Graph 版 AG/RS 区域还计入输入复制、转置和激活，分析器遇到边界变化会标记 `scope_changed`，整步结果按同一口径比较。见 C1（`results/three_components/v7/ablations/c1.json`）、C2（`results/three_components/v7/ablations/c2.json`）、C3（`results/three_components/v7/ablations/c3.json`）、联合实验（`results/three_components/v7/long201/joint.json`）。

| 显存对照 | PyTorch 分配峰值 | PyTorch 预留峰值 |
| --- | --- | --- |
| C1 关闭到开启 | 两边约 21.02 GiB | 两边约 24.17 GiB |
| C2 关闭到开启 | 19.706→21.019 GiB，增加约 **1.31 GiB** | 21.85→24.17 GiB |
| C3 关闭到开启 | 20.581→21.019 GiB | 20.68–20.70→24.17 GiB |
| 上游原版到联合 | 18.613→21.019 GiB | 约 18.68→24.17 GiB |

这些指标跨两卡取最大值，分布式 VMM 另计。`allocated` 是分给张量的内存，`reserved` 还含 allocator 保留池。选择器的 **32 GiB** 限额针对当时的 PyTorch 预留峰值，两组 C3 配对加速比的单侧 95% 分块 bootstrap 下界为 1.0466 和 1.0295。PPU 任务应重新定预算并量整卡峰值。见 v7 选择记录（`results/three_components/v7/selection/selection.json`）。

### 4.3 早期冻结结果

历史发布版的独立 kernel 检查记录 AG **265.30→258.00 μs**、RS **159.07→146.54 μs**、AR **133.31→124.02 μs**，分别下降 2.75%、7.88%、6.97%。这组独立检查使用 AG 80、RS 80、AR 132 固定 CTA，计时排除了外部清零和 rank barrier。冻结训练版的两个区组三条路径全开相对全关，整步耗时下降 **11.92%–15.12%**。当时单路径区组的 AG、RS、AR 训练路径分别下降 **9.20%、8.13%、4.59%**。见 冻结版性能汇总（`results/PERFORMANCE_SUMMARY_ZH.md`）。

## 5. 在 PPU 上从离线包跑到完整训练

### 5.1 准备环境与传入文件

用能 SSH 的 Mac 从 [GitHub 离线包页面](https://github.com/Leewin239/tilespanv1/blob/main/tilespan-ppu-offline-20261210.tar.gz)下载，再经 SSH 把包传到 PPU。`PPU` 换成已有 SSH 别名。前两条在 Mac 执行，SSH 后的命令在服务器执行。

```bash
scp ~/Downloads/tilespan-ppu-offline-20261210.tar.gz PPU:~/
ssh PPU
tar -xzf ~/tilespan-ppu-offline-20261210.tar.gz
cd ~/tilespan-ppu-offline-20261210
sha256sum -c SHA256SUMS
```

如果 SSH 命令能执行但 SFTP 上传不可用，从 Mac 执行 `ssh PPU 'cat > ~/tilespan-ppu-offline-20261210.tar.gz' < ~/Downloads/tilespan-ppu-offline-20261210.tar.gz`，随后登录服务器解压。包内有源码、实验清单和首测程序。PPU 训练镜像、Megatron 依赖、模型权重、tokenizer、转换后的 checkpoint 及训练数据需要使用服务器已有副本或另外离线准备。首测可先用合成数据。

登记目标机的实际型号、卡数、节点数、ICN 域、镜像、SDK、PyTorch、Megatron、TE、通信库版本，以及 TP rank 到物理卡的映射。官方资料列有 PCCL、卡间诊断工具和性能分析工具，部分云训练镜像使用 ACCL-P。真武 SDK 中的 `sailSHMEM` 是细粒度通信后端候选，实际接口和运行能力以分配到的型号与镜像为准。810E 的卡序搜索经验单列，M890 需要按实测拓扑核对。 [真武规格](https://help.aliyun.com/zh/document_detail/3175802.html) · [SAIL 软件栈](https://help.aliyun.com/zh/document_detail/3175804.html) · [SDK 互联库](https://help.aliyun.com/zh/document_detail/3030339.html) · [810E 卡序工具](https://help.aliyun.com/en/document_detail/3031983.html)

### 5.2 两卡首测命令

激活目标 PPU 训练环境，沿用作业分配给你的两张可见卡。以下用 `nccl` 作为 PyTorch 后端名的例子，目标镜像如注册了不同名称，就使用它的名称。第一条通过后再单独运行图重放检查。

```bash
set -o pipefail
BACKEND=nccl
timeout -k 15s 5m python -m torch.distributed.run \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29451 \
  --nproc-per-node=2 scripts/ppu_mlp_smoke.py --backend "$BACKEND" \
  --tokens 128 --hidden 128 --ffn 256 2>&1 | tee ppu-smoke.log

timeout -k 15s 5m python -m torch.distributed.run \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29452 \
  --nproc-per-node=2 scripts/ppu_mlp_smoke.py --backend "$BACKEND" \
  --tokens 128 --hidden 128 --ffn 256 --graph-probe 2>&1 | tee ppu-graph.log
```

第一条成功时会输出 `retention_abba`，包含反向重新汇集和直接复用两条路径的逐步时间、跨 rank 的 PyTorch 分配峰值与两组降幅。第二条两个 rank 都应输出 `graph_replay` 的 `passed: true`。小形状通过后，第一条可换成 `--tokens 4096 --hidden 2048 --ffn 6144 --warmup 10 --steps 40`。这两项是局部机制验证。完整训练步还需加入真实模型、数据和优化器。如果 BF16 首测失败，留原日志，可用 `--dtype fp32` 定位是精度路径还是通信初始化。不同精度的性能分开报告。

### 5.3 完整模型分阶段接入

| 阶段 | 实现与对照 | 进入下一阶段的证据 |
| --- | --- | --- |
| P0 环境和通信 | 在同一 PPU 节点跑三种集合通信、BF16 GEMM 和局部前后向。核对设备、SDK 及通信链路。 | 两卡数值检查通过，留每个 rank 的日志。 |
| P1 建立两条基线 | 先用目标镜像的原生 Megatron 路径，拿本地 checkpoint 和 mock 数据做 3 个更新，再用固定本地训练数据。随后对同一模型适配 TileScale 原版三条路径，关闭 TileSpan。先尝试 H100 的批量、形状、精度和 TP2+SP。形状或精度有变化时另开区组。 | 原 PPU 与 TileScale 适配版分别跑通真实前后向和优化器更新，loss 和梯度满足约定校验。留各自的阶段时间、通信次数、完整步和显存。 |
| P2 组件二 | 在适配后的 TP+SP MLP/线性层入口保留前向已汇集的输入。两臂使用同一数学路径，只切换反向复用或重新 Gather。再把 gate/up、activation 和配套重建路径分别接入。 | 参考梯度和训练轨迹通过，对应反向 Gather 在 trace 中确实减少。完成此单变量对照后，再跑与 H100 C2 对应的组合对照。 |
| P3 组件三 | 如果图首测通过，把两组前向捕获接到真实训练，和同一适配路径的逐项提交比较。核对稳定地址、动态输入刷新、不同输入、捕获开销和图池。 | 换输入重放正确、长测能前进、在同预算下缩短完整步。图路径不适用时，可继续比较其他被实机验证的调度方式。 |
| P4 组件一 | 先验证投影输出视图与残差/RMSNorm 消费。在 PPU 可用实现中，单独验证 `AllGather → GEMM` token 行分块和可读通知，之后再扩到 RS/AR。 | 读到正确版本、归约贡献齐全、缓冲不早覆盖。真实训练跑稳，能从时间线上看到少等或少复制。 |
| P5 三组对照与放大 | 同卡同配置跑原 PPU、TileScale 适配版和 TileSpan 优化版。以同一个 TileSpan 联合候选逐项移除组件。TP2 稳定后再测可用 TP4/TP8，或者在相同 TP 度比较节点内与同 ICN 域跨子节点。 | 对原 PPU 的端到端收益、相对 TileScale 的增量收益和各项消融都有独立验证，能够区分改变卡数与改变物理链路的影响。 |

H100 的 `scripts/train.sh` 和 `scripts/run_dependency_smoke.py` 可复用实验组织方式。现有入口含 `nvidia-smi`、硬编码形状、NVIDIA VMM、多播以及固定 Megatron/TE 绑定。PPU 适配先从目标镜像原生入口建立，首测和可复用的依赖、候选、审计脚本已随包提供。

### 5.4 失败和低收益的排查顺序

| 症状 | 优先检查 | 下一条可区分原因的证据 |
| --- | --- | --- |
| `torch` 看不到卡、后端注册名无效、导入 TE 失败 | 镜像、驱动与 SDK 配套，加载了哪套 PPU PyTorch、TE 和通信库，是否拿到两张可见设备。 | 设备枚举、模块版本、两进程初始化、镜像原生例程。 |
| 单卡可用，两卡慢或停在 collective | rank 组与链路、调用顺序、形状、数据类型、各进程活性。图路径分开验证普通调用和两组捕获。 | 双 rank 最后一个完成阶段、collective 序号、拓扑与同尺寸原生通信结果。 |
| 图可捕获但换输入输出错误 | 固定地址是否变化、动态输入有没有刷新、写后通知及图间缓冲复用顺序。 | 换两份以上输入与普通执行对照，检查梯度和多步前进性。比较 v6/v7 的排空与同步记录。 |
| 反向少一次 Gather，整步接近持平 | 原 Gather 是否被重叠，或者候选多了复制、转置和分配；峰值是否挤占图池和暂存空间。 | 原 Gather 的暴露时间、候选关键路径与各 rank 真实峰值。 |
| 分块后变慢 | 小消息启动、信号/轮询成本、GEMM 粒度、通信和计算共享资源。 | 固定总字节，扫分块大小，分别测独立通信、独立 GEMM、串行与并发。正式测整步时另关 profiler 跑。 |
| 有速度收益但显存超预算 | 哪些值跨层存活、通信缓冲、Graph 池和碎片。 | 同时提供 PyTorch 分配、预留和设备/进程峰值，记录最高卡并比较不同保留集合。 |

## 6. 怎样在 PPU 上找到能写成论文的 insight

### 6.1 先问一个可以被证伪的问题

**PPU 上少搬的数据，原来有多少真的挡住了计算？** 先固定 Qwen 的 TP+SP 布局，追踪同一份 MLP 输入激活。前向尽早交付已可读的 token 块，可能让 GEMM 早点开始。把某些块留到反向，又可能省一次汇集。细分会新增通知和调度开销，保留会占用后续算子和图所需的显存。**拟验证的 insight 是，在同一显存上限下，最值得提前交付和保留的数据取决于它在实际训练关键路径上造成的等待。改变交付方式、通信链路或图内缓冲，有可能改变最划算的保留方案。**

这个假设可以被否定。如果 Gather 总能被其他计算遮住，取消它可能几乎不改变整步。如果高速链路已经让暴露时间很短，小块通知也可能比等待更贵。这样的负结果可以说明该方案在哪些条件下值得用。

### 6.2 从真实训练时间线收集什么

先在原 PPU 方案抓一个包含前向和反向的稳态短 trace，TileScale 适配跑通后再以同一口径抓一次。优先追踪一个代表层，再检查靠前、靠后的层和不同训练步。能用 Asight Systems 或镜像已验证的 profiler 时，先看事件时间线。需要核查计算与通信是否抢资源，再测少量代表算子。最终性能另用关闭 profiler 的运行。 [SAIL 性能分析工具](https://help.aliyun.com/zh/document_detail/3175804.html)

| 要区分的现象 | 给同一层、rank 和数据块记录的事件 | 据此改哪一处 |
| --- | --- | --- |
| 慢 rank 的数据还没算出来 | 前序计算完成、各 rank 进入 collective、CPU 提交 | 找到晚到的必要生产者，检查有没有其他已齐的块可先算。跨 rank 比较前先对齐时钟。 |
| 数据已有，搬运或发布迟 | 跨卡通信开始/结束、目标端收到可读信号、字节数和实际链路 | 传输占主导时先查有效带宽和拓扑。标准 collective 的结束事件只能证明整段完成，块级可读时间要由支持分块的后端或探针记录。 |
| 数据齐了，计算还没跑 | 必要输入就绪、其他前置条件完成、CPU 提交、消费 GEMM 首次运行 | 如果在等无关数据，试 C1 细化等待。如果空档来自提交，试 C3 分组。 |
| 同时传和算，两边变慢 | 同形状 GEMM 独跑、collective 独跑、串行与并发的时间 | 计算、通信都变慢时，先扫分块大小或目标镜像提供的通信资源设置，量化争用再决定计划。 |
| 反向又搬一次同样的数据 | 前向完整输入形成、释放、反向 Gather 与权重梯度的依赖，以及保留期间活跃显存 | 这次 Gather 出现在关键路径上时，优先试 C2。Gather 已被盖住时，比较只保留部分层及继续重建。 |

只把真正拖延训练步的等待算作收益机会。设备工作往往重叠，不能把多个区间直接相加。跨 rank trace 若未对齐，可先使用共同事件做对齐，或报告同一 rank 内的间隔。不要直接用两张卡独立时钟的绝对时间相减。 [同步等待论文的测量方法](https://arxiv.org/html/2608.22503v2#S3)

以 Qwen 当前形状为例，一层完整输入是 `4096 × 2048 × 2` 字节，即 **16 MiB**。TP2 等分 token 行时，每卡需要接收的另一半逻辑输入是 **8 MiB**。这是为首轮测试选通信尺寸的估算，实际链路字节以数据布局、通信实现和 profiler 为准。8 MiB 消息即便完全省掉，收益也取决于它原来在多大程度上推迟了权重梯度计算。

### 6.3 先做最小因果对照，再验证联合计划

1. **隔离反向重汇集。** 只切换一次输入 Gather 与复用。两边保持同一权重梯度公式、精度和输入。检查 trace 中少了一次通信，更短的位置对应整步的关键路径。随后比较只留某些层与全留，找到每层保留代价与收益。这个实验可以在原生集合通信上先完成。
2. **隔离前向分块。** 在能够确认跨卡可读的实现上，保持总传输字节、总 token 行、数学和 TP 编组一致，比较整批完成后计算与按块开始。可以用 128/256/512/1024 行做初筛。加入相同块形状的 GEMM 独跑对照，区分粒度变化和通信收益。可在小测试中控制某个 rank 的指定生产任务稍晚完成，验证是否只有真正依赖这个块的计算被挡住。正常训练数据另跑。
3. **验证两件事是否需要一起选。** 在同一份 TileScale PPU 适配版上，先固定 C3 提交方式，做下面四组。原 PPU 方案同时作为实际端到端参照。随后如果 trace 显示提交方式或并发资源明显改变结果，再让 C3 比较相应的执行计划。

| 组 | 前向交付 | 反向策略 | 回答的问题 |
| --- | --- | --- | --- |
| B00 | TileScale 适配版的原版交付方式 | TileScale 适配版的原版重建策略 | TileScale 同机基线在等什么，每步多长，显存峰值多少 |
| B10 | 按块就绪后提前消费 | 同 B00 | 分块本身覆盖多少等待，新增通知及计算开销多少 |
| B01 | 同 B00 | 在预算内选择保留 | 跳过几次 Gather，哪些本来在关键路径上 |
| B11 | 按就绪和实测成本选择交付计划 | 在同一预算下联合选保留 | 联合选择是否优于只做一种和把两种单独调好后直接组合 |

控制模型、精度、数据、种子、卡组、优化器及批量。比较松紧至少两个显存预算、短长序列两种负载。资源允许时，在**同 TP 度**比较节点内与同 ICN 域跨子节点，再单独改变 TP 度。每个候选先跑正确性、短 trace 和筛查曲线，然后用独立 ABBA 确认。对每组收集完整步中位数和 P95、配对降幅、必要数据总字节、重复 collective 次数、暴露等待、图冷启动和最吃紧 rank 的峰值显存。

**最有价值的结果是看到选择在什么条件下变了。** 例如某配置中，反向 Gather 明显挡住权重梯度，保留少数最关键层最划算。换到另一条实测路径后，原 Gather 被盖住，图缓冲又占了更多显存，按需重建反而能让同预算计划更快。另一种可能是早到块的计算已经遮住后续通信，这时将显存留给跨前后向更有收益的值。真正的结论要由阻塞位置、通信次数、峰值和整步差值一起给出。若同一个固定方案处处获胜，可以报告适用场景，把联合选择的主张收窄。

### 6.4 用哪些证据写进论文

| 主张 | 至少需要的证据 | 何时收缩主张 |
| --- | --- | --- |
| 按真实依赖减少了前向空等 | 第一批所需数据可读后提前消费，其他块仍在传。数值和梯度通过，完整步稳定变快。 | 只有局部时间线重叠，整步持平或退化。 |
| 保留决策受关键路径和寿命影响 | 同预算下至少两种实测条件有不同的优胜保留集，能用重汇集、暴露等待和活跃峰值解释。 | 同一个固定策略覆盖所有配置，或差异落在测量噪声内。 |
| 统一选择比独立优化有额外价值 | B11 在独立运行或留出场景超过同预算强基线，也超过两种方案各自调好后直接组合的对照。 | 只剩一项有稳健收益，联合选择未超过直接组合。 |
| 结果覆盖超节点 | 在目标 PPU 实际 ICN 域内的多个组复现。有同 TP 度的节点内与跨子节点对照。 | 只有单节点两卡结果，结论限定到该配置。 |

## 7. 论文故事线与相关工作

1. **问题。** 高速互联缩短数据传输。完整训练的关键路径还取决于卡上数据什么时候真正产生、何时能被下游读取、后面会不会再用。用 PPU 基线时间线展示哪段等待占主导。
2. **方法。** 用同一份中间值的生产、可读、前向消费、反向复用及最后一次读取约束，把交接、保留和执行计划放在同一个决策问题里。合法性来自读写依赖和生命周期，性能依据目标后端实测。
3. **证据。** H100 v7 已有完整训练和直接消融。PPU 上测原 PPU、TileScale 适配版、TileSpan 优化版三组，用同预算的单变量实验解释 TileSpan 相对 TileScale 的增量，用留出实验确认对原 PPU 的整步收益。量化在哪些负载或链路条件下应该换方案，报告失败条件和选择开销。

| 相关工作 | 已覆盖的范围 | TileSpan 可验证的补充 |
| --- | --- | --- |
| ScaleWeave，Yao 等，2026 | 在 64 卡 CloudMatrix 验证二维并行。在相邻线性算子间重叠下一段权重通信和当前计算，激活交付仍在关键路径。 | 固定并行布局，验证激活按块交付及跨前后向复用，收益以整步衡量。 [ScaleWeave §IV-D](https://arxiv.org/html/2612.04762v1#S4.SS4) |
| Generalized Tensor Parallelism，Fan 等，2026 | 统一表示多种并行，按 GEMM 预取、等待并合并权重 Gather。已有 CUDA Graph 实现。 | 在仍走 TP+SP 的路径试同一次激活 Gather 内的分块消费，以及同一份激活如何留给反向。 [GTP §2–4](https://arxiv.org/html/2611.32057v2#S3) |
| The Cost of Synchronization in GPU Scale-Up Domains，Devraj 等，2026 | 量化并归因多卡到达 collective 的等待。8 卡 H200 的 Llama-3 70B 案例中，最早到达的 rank 有约 40% 的 ReduceScatter 时间用来等最慢 rank 到达。 | 在 PPU 上重新量等待分布，验证哪些等待能被无关块工作覆盖。必要生产者仍决定最早就绪时间。 [论文 v2](https://arxiv.org/abs/2608.22503v2) |
| FLUX、Entwine、HyperOffload | 已覆盖细粒度算通融合、tiled GEMM–RS 的调度与资源分配，以及图驱动超节点显存调度。 | 聚焦稠密 TP+SP 训练中，同一份 Gather 后激活在两个训练阶段的交付与留存。创新需要用同预算、强基线的整步对照支撑。 [FLUX](https://arxiv.org/abs/2406.06858) · [Entwine](https://arxiv.org/abs/2609.11562) · [HyperOffload](https://arxiv.org/abs/2602.00748) |

## 8. 交接产物及证据归档

- **第一批带回的材料**是 `ppu-smoke.log`、`ppu-graph.log`、镜像/SDK 版本、具体 PPU 型号以及两卡编组。初始化或图捕获失败时留两个 rank 的输出与最后完成的阶段。可用 `scp` 沿原路拉回 Mac。
- **整步实验要保存**实际运行清单及哈希、源码版本、通信库和环境、模型与数据标识、卡映射、逐步耗时和 loss、检查日志、峰值显存、实际 collective 次数，以及一份代表性的短 trace。探索、候选选择和独立复核分别保存。
- **H100 的复核入口**是 `scripts/audit_three_component_goal.py`。它读取原始实验的 `suite.json`、各轮 `monitor.json`、`model/train.log` 以及选择器记录。可在已有冻结实验目录用 `PYTHONPATH=src` 执行该脚本，四个参数分别指向 `runs/joint_graph_case/abba`、`runs/ablate_c1`、`runs/ablate_c2` 和 `runs/ablate_c3`，选择记录指向 `results/three_components/final_selection/selection.json`。独立 C3 有新结果时再加 `--c3-confirmation-selection`，以同一基础清单和新样本复核。
- **首批 PPU 交付**先给出原 PPU 的 Qwen 训练记录与 TileScale 适配的正确性记录，再加 C2 输入复用单变量对照。它们能直接判断基础移植进度、重复 Gather 是否挡住训练，以及第 6 节下一步应验证哪条路径。
