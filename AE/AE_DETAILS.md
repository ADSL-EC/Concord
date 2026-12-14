# L20 E2E Artifact 操作说明

本页说明 L20 多机实验的配置和计时方法。[A800 单机模拟](A800_SINGLE.md) 和 L20 四节点实验共用 `run_e2e.sh`，分别使用 `--platform a800` 和 `--platform l20`。L20 扩展实验使用 `run_scalability.sh`。

配置完成后，执行 `bash AE/run_e2e.sh --platform l20 --build` 即可编译并运行四节点实验。下文也给出分步命令。默认结果目录为 `AE/results/l20-main/`。可选的 `--run-id` 指定本次运行的名称和目录，模型由实验配置和 `--models` 决定。

## Getting Started Instructions

### 1. 登录与配置

评审通过评审系统提交公钥；硬件提供者补充入口节点、账号、SSH 端口、环境和
使用时段。实际命令从一个 Linux 控制节点执行，该节点通过 SSH 连接四个 worker。
配置 `~/.ssh/config` 中的 `node0` 至 `node3`，提前验证免密连接和主机指纹。
AE 使用严格 host-key 检查，不自动接受未知主机。
图12扩展实验最多需要16个worker，对应 `node0` 至 `node15`；控制节点可同时是worker。

```bash
cp AE/configs/cluster.example.json AE/configs/cluster.local.json
```

逐项修改机器配置：

- `python`：worker 上训练环境的 Python **绝对路径**，所选节点一致。
- `repository`：worker 独立实验目录的父路径，默认 `/workspace/concord-ae`。
  构建器在它下面按源码摘要创建独立目录，保留镜像原有仓库。
- `checkpoint_root`：本次 AE 独占的 checkpoint 根目录。
- 各节点的 SSH 别名、eth0控制IP、逐GPU的RDMA HCA和checkpoint IP、GID index。
- 每个rank的16个逻辑CPU；例子按128逻辑CPU给出，须核对真实NUMA/SMT布局。
- NCCL网卡、协议和GDR设置；默认采用此前L20使用的双eRDMA、Simple、host-buffer路径。
- tokenizer文件和WikiText索引数据的实际绝对路径。

示例中的 `REPLACE_*` 必须替换。`*.local.json`、构建产物和结果目录不会进入Git
或源码部署包。评审不需要阿里云账号，也不需要在配置中放SSH私钥内容。

### 2. 依赖与数据

依赖清单见 [README](README.md#software-dependencies)。A800与L20的软件栈可以
不同，文档不强行固定PyTorch等版本。必须在同一训练Python环境中编译native模块。

准备WikiText-en的JSONL文本输入和GPT-2词表/merges。若已有索引数据，直接填写
完整前缀，例如 `/data/wikitext_text_document`，不带 `.bin` 或 `.idx`。
从仓库根目录使用已有预处理工具的示例：

```bash
python tools/preprocess_data.py   --input /data/wikitext.jsonl --json-keys text   --output-prefix /data/wikitext   --tokenizer-type GPT2BPETokenizer   --vocab-file /data/gpt2-vocab.json   --merge-file /data/gpt2-merges.txt --append-eod --workers 8
```

将相同文件准备在所有worker的相同路径。构建时核对数据和tokenizer的SHA-256。
原始数据来源/版本、JSONL转换过程应随实际提供的数据一起补充说明。
正式配置禁止mock data；`smoke.json`显式标注smoke并使用较小模型和mock data。

管理员需预先设置足够的memlock、tmpfs空间和必要的大页。程序只记录内存配置，
不自动分配全部内存，不自动改sysctl，不创建或启动云实例。

### 3. 编译

```bash
# 不连接远端，不执行编译。
bash AE/run_e2e.sh --platform l20 --build-only --dry-run

# 部署当前源码快照并在四台worker编译。
bash AE/run_e2e.sh --platform l20 --build-only
```

构建内容：dataset helper、Gemini2/3共用扩展、BasicEC、ECCheck、Concord。
dataset helper使用所选Python的开发头文件；EC模块调用原版setup脚本，预载真实
PyTorch以避免同目录`torch.py`遮蔽。Gemini使用原生源码和当前CUDA头文件/库编译。
不会跨节点复用其他Python ABI的`.so`。

构建器校验源码摘要、GPU/HCA/GID/IP映射、CPU集合、依赖导入、数据一致性，
`rdma link`等可选诊断命令缺失或超时只记录，不中断任务；实际RDMA能力仍检查sysfs和原生库。
可以在GPU分配前完成CPU编译/导入检查；源码、命令、编译器和扩展哈希匹配时复用编译结果。
保存版本/拓扑/内存信息，并执行native模块导入检查。导入成功不等于恢复正确。
输出在 `AE/build/<build-id>/`：`manifest.json`、源码包和逐节点环境/构建日志。
`AE/build/latest.json`记录最近一次成功构建。运行前或resume时再次核对环境和数据。
改变源码、配置样例或分析程序后，需重新构建源码快照；本地`*.local.json`不参与摘要。

### 4. Smoke

```bash
bash AE/run_e2e.sh --platform l20 --config AE/configs/smoke.json --run-id smoke-01
bash AE/report.sh --run-dir AE/results/smoke-01
```

smoke仍需四台机器，测试全部模式与方案，每点两次重复、另做预热。
结果显式标注SMOKE，不混入主实验。smoke只在需要时手动选择，默认不额外运行。
首次云上运行应先单独选择 `--schemes concord --experiments saving`，再逐步扩大。

## Detailed Instructions

### 1. 主实验

```bash
# 只检查计划，可在没有GPU的Windows上用Python直接运行同一个controller。
bash AE/run_e2e.sh --platform l20 --dry-run

# 正式执行。
nohup bash AE/run_e2e.sh --platform l20   > l20-main.controller.log 2>&1 &

# 单独14B保存，或恢复实验。
bash AE/run_e2e.sh --platform l20 --run-id saving-14b --experiments saving --models 14b
bash AE/run_e2e.sh --platform l20 --run-id recovery-14b --experiments recovery --models 14b --schemes concord gemini2
```

默认seq1024、mbs4、gbs16、FP16、Adam、TP8/PP4/DP1，10B/14B/20B分别明确
保存层数/hidden/heads。gbs16采用此前Desktop对照配置。直接生成Megatron参数，
不调用硬编码A800网卡、seq4096和batch32的历史shell入口。

50个点中Gemini2/HW2标记unsupported，其余每点保留5个周期样本。
按“模型 × 方案”串行：一次save作业 → 复用checkpoint做SW/HW1/HW2 → 清理。
默认save共9轮：第1–2轮预热、第3–7轮统计、第8轮唯一一次写盘、第9轮收尾。
测量轮仍执行原版pack/encode/network，但不写checkpoint payload；第8轮不计入
Fig.9或Fig.15(a)，其checkpoint供所有后续恢复模式复用。
每种恢复模式只有一次torchrun，原版inprocess连续重复5次；不是每次重复重新启动。
完整主矩阵共15次save、34次恢复作业。没有独立validate、NaN污染或字节哈希作业。
如果只选择recovery/two_failures，则每组仅用2轮准备一份checkpoint，不测额外的save点。
Fig.15(a)/(b)直接复用这些save/HW1样本的原有分阶段数据，无需新增实验。

Concord使用原版parity异步和逐层恢复；不使用11月新增的整次`--async-save`。
ECCheck使用原版offset0：SW物理node1、HW1物理node2、HW2物理node1和node2。
其余模式按配置生成并记录失败ranks；实际进入恢复时还要核对原版推导的角色。
不支持的组合不会填0，也不会从历史实验中拿一个数替代。

### 2. 计时边界

| 字段 | 定义 |
| --- | --- |
| `save_ready_s` | 原版`e2e_s`核心D2H/通信/编码流水线窗口；排除checkpoint工作区分配、注册及文件写入，不等后台parity完成 |
| `iteration_with_save_s` | 同轮原始iteration时间减去外层save窗口，再加核心save时间 |
| `recovery_s` | 普通恢复为原版`network_encode + rebuild_sd + 状态注入/H2D`，先逐rank计算再取受影响rank最大值；Concord HW保留`concord_model_h2d.model_h2d_done_s`及流水线重叠 |
| `next_iteration_s` | 恢复后train_step的实际墙钟时间，包含其等待 |
| `wasted_time_s` | Fig.11定义的`recovery_s + next_iteration_s` |
| `save_d2h_s`、`save_net_s`、`save_encode_s` | 原版save timing字典中的D2H、Net、Enc |
| `recovery_net_s`、`recovery_decode_s`、`recovery_h2d_s` | 原版恢复timing中的Net、Dec、H2D；Concord HW使用现有pipeline和模型H2D事件 |

Concord默认开启save/recovery parity异步，后台parity不作为主指标结束点。
Concord HW使用最后模型层H2D完成事件；不是首层就绪、最后一层开始forward或整轮训练结束。
H2D事件在原版安全点解析，保留事件实际发生的相对时间，不把读取事件时的墙钟当完成点。
HW原版核心计时在workspace初始化/预加载后启动；不计进程启动和建链准备。
SW从原有分项中排除文件读取、checkpoint缓冲分配、固定内存及setup barrier；保留恢复所需的状态重建与注入。
状态注入时间是模型/optimizer的load_state_dict墙钟窗口，包含H2D，不能解释为纯DMA时间。
CSV仅输出上述核心指标；初始化等诊断项仅留在raw日志里，不增加CSV列。旧observer日志可离线重算，缺少原生核心计时则拒绝回退到外层总窗口。
AE不加入额外CUDA同步、barrier或GPU张量校验。
分阶段耗时保留原有含义：Concord的模型H2D跨度可包含流水线间隙，解码可为累计工作时间；
各阶段可能重叠，不能相加代替E2E。原版缺少的阶段保留为空并标记missing，不补零或另跑实验。

HW是原版inprocess模拟：metadata/文件保留，loader按失败角色选择恢复源。
没有销毁物理机CPU内存、重启进程或重建communicator；不将它称为完整真实故障恢复。
算法保留投稿前版本；运行失败如实记录，不自动合入11月之后的修复。

### 3. 进度、续跑与停止

```bash
bash AE/status.sh --run-dir AE/results/l20-main
bash AE/stop.sh --run-dir AE/results/l20-main

# 与原运行使用完全相同的选择参数；源码/配置/环境必须匹配。
bash AE/run_e2e.sh --platform l20 --resume
```

使用所选worker上的独占锁，拒绝其他AE运行同时占用。停止只针对本次
torchrun拥有的进程组，并核对PID启动时间；不会按python进程名全局杀任务。
控制器使用nohup留在控制节点继续运行。正常退出/中断后释放锁；控制器被强杀
或节点掉线后可能保留 `.ae-cluster-lock.json`，需确认没有活跃作业后由硬件
维护者处理。`stop.sh`不强行解锁仍在运行的控制器。

失败时立即汇报并保留已收集原始日志和失败checkpoint；可修复部署原因后resume，
重试会创建新attempt日志目录。已完成的save或恢复模式不重跑；失败模式会重新运行5个周期。
共享checkpoint在该模型/方案全部选定模式成功后清理，以避免填满tmpfs；
`--keep-checkpoints`可保留。清理严格限制在当前run/model-system/generation的独立路径。

### 4. 输出与汇总

```text
AE/results/<run-id>/
  manifest.json                   配置、源码/环境身份、状态、每点每次结果
  README.md                       结果导航及计时说明
  samples.csv                     每次重复每个指标一行；含失败记录
  summary.csv                     均值、标准差、Student-t 95% CI和n
  breakdown.csv                   Fig.15(a)/(b)逐周期E2E及阶段耗时
  raw/<model-system>/<phase-operation-attempt>/
      jobs.json                   精确启动argv和环境
      nodeN/launch.log            worker训练日志
      nodeN/events-rank-*.jsonl    运行时事件
      nodeN/result-rank-*.json     rank结果或错误
```

这些文件保存在控制节点的仓库下。每种模式结束后立即打印五个周期结果并刷新CSV/导航；默认仅生成CSV和结果导航，画图暂不接入。想复制到Windows时，
同步整个run目录即可，不需要手工搜索训练日志。

```bash
bash AE/report.sh --run-dir AE/results/l20-main
```

汇总只读取本次manifest与结构化结果，不访问GPU或SSH。rank必须到齐、样本完整，
原始打点完整后才计算统计。每个点先取同一周期的最慢rank，再对五个连续周期
计算均值与95% CI；失败、不支持、样本不完整均明确显示且不画成零值。
汇总表明确标记L20。论文参考值不参与新测量的计算。

### 5. 本地检查

```bash
python -m unittest discover -s AE/tests -v
python AE/scripts/e2e.py --platform l20 --dry-run
```

离线检查覆盖参数与投稿前parser的兼容性、矩阵/失败角色、共享checkpoint与进程内重复、最后一层H2D结束点、
缺失/重复rank与非法测量拒绝、连续周期统计、输出路径约束及dry-run不连SSH。
GPU、RDMA编译、多机正确性和实际性能需要在提供的L20机器上另做验证。

### 6. 节点扩展实验：Figure 12

顶层入口 `AE/run_scalability.sh` 顺序运行4、8、16节点下的save、SW和HW1，
每种规模15个点，每点5个连续周期样本。固定TP8/DP1，PP随节点数变为4/8/16；
seq1024、micro-batch 4、global batch 16、FP16保持不变。

扩展实验使用14B模型，三个规模使用同一模型配置。

```bash
cp AE/configs/cluster16.example.json AE/configs/cluster16.local.json
# 填写全部16台节点；也可只填当前需要的最大规模。
bash AE/run_scalability.sh --dry-run

# 最大规模构建一次，按4 -> 8 -> 16节点顺序运行。
nohup bash AE/run_scalability.sh --build \
  > l20-scale.controller.log 2>&1 &

# 也可以只选部分规模、部分方案；该选择必须保持到resume。
bash AE/run_scalability.sh --cluster AE/configs/cluster16.local.json \
  --nodes 4 8 --schemes concord gemini2 --run-id scale-subset --build

bash AE/status.sh --run-dir AE/results/l20-scale
bash AE/report.sh --run-dir AE/results/l20-scale
bash AE/stop.sh --run-dir AE/results/l20-scale
```

`--build`与`--build-manifest`二选一；两者均省略时使用最近成功构建，且必须覆盖
本次最大规模及相同源码/机器配置。构建好的16节点清单可服务其有序前4/8节点，
每次运行仍检查所用节点环境。整个扩展实验持有所选最大节点集合的独占锁。
中断后加 `--resume`，其余参数须与原运行相同；已完成规模及模式会跳过。

| 节点数 | BasicEC / Concord | ECCheck | Gemini2 / Gemini3 |
| --- | --- | --- | --- |
| 4 | RS(2,2) | RS(2,2)，1组 | 2/3副本，四节点组 |
| 8 | RS(6,2) | RS(2,2)，2组 | 副本数不变，2组 |
| 16 | RS(14,2) | RS(2,2)，4组 | 副本数不变，4组 |

这里“组”按同一local GPU rank计算，组内节点采用原版交错布局；令
`c = 节点数 / 4`，组j的物理节点为 `[j, j+c, j+2c, j+3c]`。
ECCheck原版SW会同时恢复每组rig1，因此4/8/16节点时分别影响1/2/4台，
即 `[1]`、`[2,3]`、`[4,5,6,7]`。HW1仅恢复cluster0的rig2，即node2/4/8。
**扩展实验的ECCheck SW不是统一的单物理节点故障口径**，应结合失败数量解读。
其他方案SW/HW1各影响一台。`failed_node_count`、`failed_node_ids`及编码参数
写入CSV，完整失败rank列表写入每次作业的 `jobs.json`。

父目录 `AE/results/l20-scale/` 保留选定模型、各规模状态和解析后的配置，并输出
合并 `samples.csv` / `summary.csv`；`nodes`列区分规模，统计不会跨规模混合。
子运行分别是 `AE/results/l20-scale-n4/`、`-n8/`、`-n16/`，保留完整原始输出。
复制到本地时应一并下载父目录和这些子目录；整个流程仍不要求手工提取日志。

### 7. 从其他目录启动

入口不依赖调用时所在目录。例如在 `/tmp` 下也可运行：

```bash
bash /workspace/Megatron-LM/AE/run_e2e.sh --platform l20 --dry-run
```

所有相对的配置和run目录参数都相对于**脚本所属仓库根目录**解析；外部配置请
传绝对路径。Bash入口会先切到该根目录；直接调用Python入口也有同样的路径规则。
远端torchrun明确使用部署仓库作为cwd，训练entry再次切到这个根目录，避免
模型源码内部的相对路径跟随SSH登录目录或用户当前目录。
