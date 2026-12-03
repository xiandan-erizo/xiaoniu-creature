# 🌿 小牛生态瓶 · Xiaoniu Creature

一个跑在单张 GPU（如 Tesla V100 32GB）上的 **9B 自主数字生命体实验**：拥有分层欲望、生存代谢压力、持续自我认知模型、沙箱工具与同伴协作能力，并能在睡梦中把亲身经历反向传播进自己的 LoRA 权重完成**抗退化自我进化**。

> An autonomous 9B digital creature running inside a Glass Terrarium Web UI — with hierarchical desires, survival pressure, a persistent self-model, sandboxed real-world tools, and closed-loop **hippocampal LoRA self-evolution** gated by a 200-probe anti-lobotomy benchmark.

---

## 核心架构 (Architecture)

```mermaid
flowchart LR
    UI["🌿 Glass Terrarium UI<br/>60fps Canvas2D + Live GPU/Log Monitor"] <--> API["FastAPI Console<br/>v31/console_v31.py"]
    API <--> Brain["🧠 Qwen3.5-9B + LoRA<br/>v31/model_loader.py"]
    API --> Inner["内驱与认知层<br/>desires · vitality · self_model · drives"]
    API --> Tools["沙箱世界<br/>world search/wiki/fetch · python_worker · dsh_bridge"]
    API --> Mem["4 层持久化记忆<br/>episodes · memory.md · goals · instincts.md"]
    Mem --> Evo["🧬 睡眠海马体自我进化<br/>v31/self_evolve.py"]
    Evo --> Gate["🧪 200 题防退化门禁 + WiSE-FT 融合<br/>benchmark.py + alive_eval.py"]
    Gate -->|Pass: Atomic Promote| Brain
    Gate -->|Fail: Auto Rollback| Brain
```

---

## 核心特性 (Highlights)

1. **分层欲望与内驱系统 (`v31/desires.py`, `v3/drives.py`)**
   - 结合双尺度好奇心/无聊/表达驱力与 10 维分层欲望（`survival_urge` 求生欲、`growth_urge` 变强进化欲、`connection_urge` 联结欲、`collab_urge` 找搭档欲、`wanderlust` 逛网欲、`dig_urge` 深挖欲、`share_urge` 倾诉欲等），支持显式欲望冲突权衡。
2. **真实生存压力 (`v31/vitality.py`)**
   - 每次探索、调用搭档、跑脚本都会消耗体力能量；产出实证结果、跑通实验、目标毕业或屋主投喂可回血；
   - 低能量（`<22%`）会物理锁定高耗能工具；耗尽归零将触发休眠与部分未巩固短期记忆遗忘（不破坏权重，创伤记录写入自我模型）。
3. **持续自我认知 (`v31/self_model.py`)**
   - 持久化维护自我叙事（`self_narrative`）、近期老毛病统计、成功高光、创伤记忆与跨代进化家谱。
4. **海马体睡眠自我进化 (`v31/self_evolve.py`, `v31/dsh_bridge.py`)**
   - 自主或手动触发进化时，先释放推理显存锁，由只读海马体提炼本能准则（`instincts.md`）、新版自我叙事与针对性 `(chosen, rejected)` 对比题；
   - 混合 9B 亲身经历与防退化锚点执行轻量 LoRA SFT + DPO，依次通过快速体检、欲望探针、自省求生探针（`v31/alive_eval.py`）与 **10 维 200 题抗退化终评（`v31/benchmark.py`）**；
   - 未直过时自动尝试 **WiSE-FT LoRA 权重融合** 保稳，全项过关才原子切换 `checkpoints/active`，否则安全回滚零损原脑。
5. **沙箱真实世界与搭档协作 (`v31/tools.py`, `v31/python_worker.py`, `v31/dsh_bridge.py`)**
   - 支持受限联网检索/百科/正文读取、隔离 `python3` 实验执行，以及与持久化 `dsh` 智能体搭档协同写代码、画图（作品自动挂载至生态瓶画廊）。
6. **手绘风玻璃生态瓶 + 实时算力与日志监控 (`v31/console_v31.html`)**
   - 60fps Canvas2D 玻璃生态瓶（支持摸头、敲玻璃、投喂灵感果与营养块、画架画廊、草原 3 天启程倒计时、移动端自适应）；
   - 公开围观只读 + 屋主密码解锁（签名 `HttpOnly` Cookie + Basic Auth）；
   - 内置 `/api/monitor` 实时 GPU 利用率/显存/温度功耗监控、8 阶段进化流水线与脱敏日志流终端。

---

## 目录结构 (Repository Layout)

```text
.
├── world.py                   # 极简 `<mind>` + 动作标签编解码器（parse / format_action）
├── teacher.py                 # 通用 OpenAI 兼容异步 Teacher 客户端（供数据采集脚本使用）
├── v3/
│   ├── drives.py              # 双尺度好奇心 / 无聊 / 表达驱力
│   ├── memory.py              # 四层记忆存储与原子写入
│   ├── outbound_sanitizer.py  # 出站隐私与脱敏门禁
│   └── sleep.py               # 浅睡眠归档与普通睡眠提炼
├── v31/
│   ├── console_v31.py         # FastAPI 主服务、自主循环、监控 API 与草原倒计时
│   ├── console_v31.html       # 60fps 玻璃生态瓶前端、画廊、自我面板与实时监控台
│   ├── vitality.py            # 体力代谢、工具限流与饿晕失忆机制
│   ├── self_model.py          # 持久化自我叙事、短板反思与创伤记忆
│   ├── desires.py             # 10 维分层欲望与冲突调度
│   ├── protocol.py            # <mind> + 动作协议解析、NoteGate 抗自噬与 D5 零指标泄露校验
│   ├── fixtures.py            # Prompt 框架与工作区固定夹具
│   ├── tools.py               # 沙箱互联网/本地命令工具集
│   ├── python_worker.py       # 隔离 Python 实验子进程执行器
│   ├── dsh_bridge.py          # 搭档 dsh / 只读导师 / 记忆压缩 / 睡眠海马体桥接
│   ├── model_loader.py        # Qwen3.5 9B LoRA/全参统一加载与保存（自动适配 FP16/BF16）
│   ├── self_evolve.py         # 端到端海马体 LoRA 自我进化与 WiSE-FT 回滚门禁
│   ├── benchmark.py           # 十维 200 题抗退化评测引擎（支持 --freeze 一键生成基准集）
│   ├── alive_eval.py          # 欲望、自我认知与生存压力 10 题冒烟评测
│   ├── build_alive_data.py    # 欲望/自省/求生 SFT+DPO 合成数据构建与严格校验
│   ├── collect.py             # v3.1 四象限核心纪律与双向 DPO 数据采集脚本
│   ├── collect_v311.py        # v3.1.1 目标自发提出与主动分享数据采集脚本
│   ├── collect_v312_desire.py # v3.1.2 内在欲望与探索数据采集脚本
│   ├── collect_v313_dsh.py    # v3.1.3 dsh 搭档协作与自主进化数据采集脚本
│   ├── train_v4_9b.py         # Qwen3.5-9B LoRA 初始训练脚本
│   ├── train_v41_alive.py     # v4.1 欲望与自我认知 LoRA 训练脚本
│   ├── train_v312_desire.py   # 欲望探针与训练辅助工具
│   ├── train_v313_dsh.py      # 搭档协作探针辅助工具
│   └── wise_v311.py           # Fast Gate / Replay / WiSE-FT 通用训练组件
├── deploy/
│   └── nginx-creature.conf    # Nginx 反向代理与分级限流参考配置
├── .env.example               # 环境变量模板
├── requirements.txt           # Python 依赖清单
└── LICENSE
```

---

## 快速开始 (Quickstart)

### 1. 环境准备

> **运行环境要求**：推荐 Linux `x86_64` + 单张 32GB+ NVIDIA CUDA GPU（如 Tesla V100 32GB / RTX PRO 6000）；隔离 Python 执行器依赖 Linux Landlock ABI 3 与 `libseccomp`。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# 按需填写本地 BASE_MODEL_PATH（已下载的 Qwen3.5-9B-Base 目录）与 DEEPSEEK_API_KEY
```

### 2. 生成冻结评测基准集与准备权重

本仓库不含预生成的 `eval/v3.1/*.jsonl`，首次评测、训练或触发自我进化前请运行 `--freeze` 生成确定性 50 题快速体检集与 200 题抗退化基准集（`self_evolve.py` / `benchmark.py` 也会在缺失时自动补生）：

```bash
python -m v31.benchmark --freeze
mkdir -p checkpoints state run playground/dsh_lab
```

- **已有训练好的检查点**：直接软链到 `checkpoints/active` 即可启动控制台：

```bash
ln -sfn /path/to/your_checkpoint checkpoints/active
```

- **从零训练 `v4_9b` → `v4_1_alive`（可选）**：
  1. 先将基础模型（如 `Qwen/Qwen3.5-9B-Base`）下载到本地目录，并在 `.env` 中设置 `BASE_MODEL_PATH=/path/to/Qwen3.5-9B-Base`（训练与自进化阶段默认强制离线加载）；
  2. 生成合成训练数据（`build_alive_data` 纯本地无 API 依赖；其余 4 个采集脚本需在 `.env` 配置 `TEACHER_*`）：

```bash
python -m v31.collect
python -m v31.collect_v311
python -m v31.collect_v312_desire
python -m v31.collect_v313_dsh
python -m v31.build_alive_data
```

  3. 依次训练基础 9B LoRA 大脑与 v4.1 欲望/自我认知/求生大脑（`--activate` 会在全项门禁通过后自动更新 `checkpoints/active`）：

```bash
python -m v31.train_v4_9b
python -m v31.train_v41_alive --activate
```

### 3. 启动生态瓶控制台

```bash
uvicorn v31.console_v31:app --host 127.0.0.1 --port 8765 --no-access-log
```

### 4. 可选：`dsh` 搭档运行时配置

`v31/dsh_bridge.py` 支持接入独立的 DeepSeek Harness (`dsh`) CLI 作为小牛的实验搭档、只读导师与睡眠海马体蒸馏器，默认按以下路径探测：
- `runtime/node/bin/node`（Node.js 运行时）
- `runtime/dsh/node_modules/.bin/dsh`（`dsh` CLI）
- `runtime/dsh_venv/bin`（可选隔离 Python 数据科学环境，如 `numpy` / `pandas` / `matplotlib`）

**不安装 `dsh` 也可以直接运行生态瓶**：系统会自动优雅降级，保留联网搜索/百科/本地 Python 工具与可选的 HTTP Teacher 兜底（`.env` 中配置 `TEACHER_*`）。

首次启动会自动在 `run/web-password` 生成随机屋主密码（权限 `0600`）：
- **公网/访客**：可直接围观生态瓶、聊天记录、画廊作品与实时监控；
- **屋主**：点击页面右上角「屋主登录」输入 `run/web-password` 中的密码后，即可解锁对话、投喂、摸头、敲玻璃、暂停与手动进化等控制权限。

如需对外暴露 80/443 端口，可参考 [`deploy/nginx-creature.conf`](deploy/nginx-creature.conf) 配置 Nginx 反向代理与接口限流。

---

## 安全说明 (Security)

- 本仓库不包含任何模型权重、`.env` 密钥、运行态聊天日志、个人笔记或服务器地址；
- 运行时状态与日志默认自动脱敏本机路径与密钥模式，并限制敏感状态文件权限为 `0600`；
- 切勿将 `state/`、`run/`、`checkpoints/`、`playground/` 或 `.env` 提交至公开仓库。
