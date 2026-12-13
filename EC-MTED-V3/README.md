# EC-MTED V3: Evidence-Coupled Markov Tissue Evolution Dynamics

面向**术前（UCSF-PDGM, 4 类）与术后（UCSF-ALPTDG, 5 类含切除腔 RC）脑胶质瘤多模态 3D MRI 统一分割**的独立可复现代码工程（`ec-mted-v3` 正式冻结版本）。

> 本目录为完全独立的 **TRUE V3** 项目包：全部 22 个协议核心文件与正式训练权重 `full_v3_final/checkpoint_best.pt`（Epoch 1000，参数量 **8.00M / 8,000,580**）已完成 **100% SHA256 一致性校验**，不依赖外部主仓库即可独立导入、校验权重、训练、验证与推理。

---

## 1. 核心特性

- **单一模型统一术前与术后分割**：输入标准 4 模态 3D MRI（`FLAIR / T1 / T1ce / T2`），直接输出 5 类概率分布（`BG / NETC / SNFH / ET / RC`），**推理期不依赖任何治疗阶段标签或外部分类路由**。
- **概率单纯形可逆马尔可夫演化解码器**：摒弃传统黑盒卷积解码头，以 4 尺度 6 步显式算子分裂演化作为唯一解码器：
  1. 贝叶斯对数域证据同化（Evidence Assimilation）
  2. 共享速度场半拉格朗日空间输运（Semi-Lagrangian Transport）
  3. 7 区域解剖壁垒门控 6 邻域各向异性扩散（Barrier-Gated Anisotropic Diffusion）
  4. 满足细致平衡与平滑 CFL 步长的可逆马尔可夫类对交换（Reversible Markov Exchange）
- **跨阶段类别形态解耦**：通过 7 区域嵌套解剖层级（$\text{AF} = \text{WT} \cup \text{RC}$）派生扩散壁垒与 4 组界面电导门控，并结合前向可微局部缺席/体积预算惩罚 $\lambda_{\text{bud}}$ 主动回流术前缺席 RC 假阳性。
- **极致轻量高效**：总参数量仅 **8.00M**（约 **485 GFLOPs** @ `128³`），单张 24 GiB GPU（RTX 4090 D）可完整运行 1000 epoch 训练与 8-view TTA 滑窗推理。

---

## 2. 目录结构

```text
EC-MTED-V3/
├── README.md                          # 本说明文件（环境、运行命令与核心指标）
├── 项目详细解说文档.md                  # 深度技术解说（动机、公式、代码映射、实验与答辩要点）
├── requirements.txt                   # Python 依赖清单
└── vaco_next/
    ├── __init__.py
    ├── ec_mted/                       # EC-MTED V3 核心包（protocol_version = "ec-mted-v3"）
    │   ├── config.py                  # 冻结超参、模型/演化/损失/训练/评测协议配置
    │   ├── types.py                   # EncoderPyramid / ScaleEvidence / EvolutionTrace / ECMTEDOutput
    │   ├── regions.py                 # 5 类标签与 7 区域嵌套解剖目标/稀疏类预算真值
    │   ├── encoder.py                 # 4 路独立模态 Stem + 轻量 MedNeXt 3D 编码器 (1,1,1,1,2)
    │   ├── evidence.py                # 分模态可靠性加权证据头 + 7 区域层级 + 局部证据预算头
    │   ├── operators.py               # FP32 单纯形投影、同化、半拉格朗日输运、壁垒扩散、可逆交换
    │   ├── evolution.py               # FeatureLiftStage + 全局规则上下文 + MarkovEvolutionCell
    │   ├── model.py                   # ECMTED 端到端主模型（4 尺度 6 步演化）
    │   ├── losses.py                  # 加权 CE + 存在感知 Dice + 层级区域/界面损失 + 证据与预算损失
    │   ├── data.py                    # 1:1 源域平衡 + 三模式采样（常规/难正/难负）
    │   ├── trainer.py                 # 训练主循环、断点续训、协议指纹与原子保存
    │   ├── evaluate.py                # 全卷滑窗推理、8-view TTA、临床指标与患者级 Bootstrap
    │   ├── diagnostics.py             # 演化轨迹与算子诊断导出
    │   ├── exploratory_test.py        # 固定配对测试集（180 例）8-view TTA 推理入口
    │   ├── export_predictions.py      # 预测掩膜导出工具
    │   ├── explainability_figures.py  # 机理可解释性图表生成脚本
    │   ├── engineering.py             # 工程门控（显存/步时/数值稳定性测试）
    │   └── __main__.py                # CLI 主入口
    ├── modern_baseline/               # V3 依赖的基础残差块、增强、优化与评测算子
    ├── pdgm_alptdg_training/          # schema v2 缓存索引读取（IndexedCase / load_index_cases）
    └── prepost_training/              # 1:1 源域平衡批采样器（BalancedSourceBatchSampler）
```

---

## 3. 环境配置

推荐环境：Windows / Linux，Python 3.8–3.10，PyTorch >= 2.0（支持 CUDA & `bfloat16`），单卡 >= 24 GiB 显存（如 RTX 4090 / 4090 D）。

```powershell
pip install -r requirements.txt
```

在项目根目录运行所有命令前，确保当前目录为 `D:\Desktop\EC-MTED-V3`（或将该目录加入 `PYTHONPATH`）：

```powershell
cd D:\Desktop\EC-MTED-V3
$env:PYTHONPATH = "D:\Desktop\EC-MTED-V3"
```

---

## 4. 数据格式约定

模型输入依赖 `pdgm_alptdg_cache_v2` 的 `cache_index.json`（`schema_version = 2`）：
- **官方批准划分（患者级严格隔离，零泄漏）**：
  - `train`：779 例（UCSF-PDGM 375 例 + UCSF-ALPTDG 404 例）
  - `val`：137 例（UCSF-PDGM 65 例 + UCSF-ALPTDG 72 例）
  - `paired_test`：180 例（59 个同一患者配对组：UCSF-PDGM 60 例 + UCSF-ALPTDG 120 例）
- **单病例 `.npz` 键 `data`**：形状 `[5, D, H, W]`（`float32`），前 4 通道固定顺序为 `(FLAIR, T1, T1ce, T2)`，第 5 通道为整数标签：
  - `0 = BG`（背景）
  - `1 = NETC`（非强化肿瘤核心）
  - `2 = SNFH`（周围非强化 FLAIR 高信号 / 水肿）
  - `3 = ET`（强化肿瘤组织）
  - `4 = RC`（术后切除腔；术前 PDGM 病例中严格不含该类）

---

## 5. 快速使用命令（PowerShell）

> 示例中 Python 路径按本地 `unetr_pp` 环境给出，可根据实际环境替换。

### 5.1 查看 CLI 帮助
```powershell
cd D:\Desktop\EC-MTED-V3
& 'D:\anaconda3\envs\unetr_pp\python.exe' -m vaco_next.ec_mted --help
```

### 5.2 工程门控检查（单卡显存 / 步时 / 数值稳定性）
```powershell
& 'D:\anaconda3\envs\unetr_pp\python.exe' -m vaco_next.ec_mted engineering-gate `
  --cache-index 'D:\PycharmProjects\MedNeXt-main\paper3_data\pdgm_alptdg_cache_v2\cache_index.json' `
  --output-dir '.\runs\engineering_gate' `
  --workers 2
```

### 5.3 正式训练（1000 epochs × 250 steps）
```powershell
& 'D:\anaconda3\envs\unetr_pp\python.exe' -m vaco_next.ec_mted train `
  --cache-index 'D:\PycharmProjects\MedNeXt-main\paper3_data\pdgm_alptdg_cache_v2\cache_index.json' `
  --output-dir '.\runs\ec_mted_v3_full' `
  --workers 2 `
  --confirm-full-training
```

断点续训：
```powershell
& 'D:\anaconda3\envs\unetr_pp\python.exe' -m vaco_next.ec_mted train `
  --cache-index 'D:\PycharmProjects\MedNeXt-main\paper3_data\pdgm_alptdg_cache_v2\cache_index.json' `
  --output-dir '.\runs\ec_mted_v3_full' `
  --resume '.\runs\ec_mted_v3_full\checkpoint_latest.pt' `
  --workers 2 `
  --confirm-full-training
```

### 5.4 验证集评测（137 例，可选 `none` / `8view` TTA）
```powershell
& 'D:\anaconda3\envs\unetr_pp\python.exe' -m vaco_next.ec_mted validate `
  --cache-index 'D:\PycharmProjects\MedNeXt-main\paper3_data\pdgm_alptdg_cache_v2\cache_index.json' `
  --checkpoint 'D:\PycharmProjects\MedNeXt-main\paper3_runs\ec_mted\full_v3_final\checkpoint_best.pt' `
  --tta 8view `
  --output '.\runs\val_8view.json'
```

### 5.5 固定配对测试集推理（180 例，8-view TTA）
```powershell
& 'D:\anaconda3\envs\unetr_pp\python.exe' -m vaco_next.ec_mted.exploratory_test `
  --cache-index 'D:\PycharmProjects\MedNeXt-main\paper3_data\pdgm_alptdg_cache_v2\cache_index.json' `
  --checkpoint 'D:\PycharmProjects\MedNeXt-main\paper3_runs\ec_mted\full_v3_final\checkpoint_best.pt' `
  --output '.\runs\paired_test_8view.json' `
  --confirm-exploratory-paired-test
```

### 5.6 单病例机理诊断与演化轨迹导出
```powershell
& 'D:\anaconda3\envs\unetr_pp\python.exe' -m vaco_next.ec_mted diagnose `
  --cache-index 'D:\PycharmProjects\MedNeXt-main\paper3_data\pdgm_alptdg_cache_v2\cache_index.json' `
  --checkpoint 'D:\PycharmProjects\MedNeXt-main\paper3_runs\ec_mted\full_v3_final\checkpoint_best.pt' `
  --case-id 'alptdg_100093_time1' `
  --output-dir '.\runs\diagnostics' `
  --dense-fields
```

---

## 6. 核心实验结果汇总（EC-MTED V3，8.00M 参数）

### 6.1 内部配对测试集（180 例，8-view TTA，present-only 均值）

- **治疗前（UCSF-PDGM, 60 例）**：
  - `NETC`: `0.8499 / 7.35 mm` | `SNFH`: `0.9073 / 2.60 mm` | `ET`: `0.9015 / 2.60 mm` | `TC`: `0.9350 / 2.94 mm` | `WT`: `0.9481 / 3.01 mm`
  - **Avg**：**`0.9084` DSC / `3.70 mm` HD95**（优于 `MedNeXt-S` 的 `0.9033 / 4.79 mm`）
- **治疗后（UCSF-ALPTDG, 120 例）**：
  - `NETC`: `0.5944 / 10.49 mm` | `SNFH`: `0.8743 / 2.79 mm` | `ET`: `0.7997 / 5.08 mm` | `RC`: `0.7437 / 10.66 mm` | `TC`: `0.7925 / 5.49 mm` | `WT`: `0.8882 / 2.73 mm`
  - **Avg**：**`0.7821` DSC / `6.20 mm` HD95**（相对 `MedNeXt-S` 的 `0.7677 / 12.49 mm`，DSC 提升 **`+1.44%`**，HD95 下降 **`-6.29 mm`**）

### 6.2 外部跨中心零样本验证（MSD / BraTS-484，零微调，8-view TTA）

| 方法 | WT (n=484) | TC (n=484) | ET (n=472) | Avg (DSC % / HD95 mm) |
| :--- | :---: | :---: | :---: | :---: |
| MedNeXt-S（MICCAI 2023） | 87.26 / 10.00 | 73.18 / 30.39 | 73.83 / 22.01 | 78.09 / 20.80 |
| **EC-MTED V3（Ours）** | **88.05 / 9.13** | **74.25 / 18.55** | **75.10 / 13.46** | **79.13 / 13.71** |

更多方法原理、数学公式、代码逐模块解析及论文/答辩支撑材料，请参阅同目录下的 [项目详细解说文档.md](./项目详细解说文档.md)。
