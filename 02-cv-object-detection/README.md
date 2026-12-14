# 目标检测：YOLO26

中文课程（母本） · [English mirror](../english/02-cv-object-detection/README.md) · [中文总览](../README.zh-CN.md)

## 从 Notebook 开始

两份正式课件都在 [notebooks/](notebooks/)，中英文使用相同的实验流程和只读数据。建议按编号学习。

| Notebook | 任务 | 重点 |
| --- | --- | --- |
| [01 石头剪刀布检测](notebooks/01-yolo26-rock-paper-scissors.ipynb) | 使用 YOLO26n 检测石头、剪刀、布 | 从数据准备、训练和测试评估走到单张图片预测，完成第一个目标检测实验 |
| [02 车流量统计](notebooks/02-yolo26-vehicle-counting.ipynb) | 检测五类车辆，在视频中跟踪并统计过线次数 | 在图片检测和计数的基础上，引入跨帧跟踪和过线判定 |

两份 Notebook 都内嵌了真实运行的「预期输出」和配图，清除 Jupyter 原生输出后仍可对照。

## 运行

中英文共用同一套依赖与同一份只读数据。依赖由仓库根的 `pyproject.toml` + `uv.lock` 锁定，`uv sync` 一次即覆盖两个语言版本，两侧 notebook 的内核都是根 `.venv`。首次导入手势数据包，在仓库根目录运行。手势实验使用 [Rock-Paper-Scissors v1 的 YOLO26 导出](https://universe.roboflow.com/melikeavan/rock-paper-scissors-ishcs/dataset/1)。训练 3,939 张、验证 338 张、测试 186 张，类别编号为 `0=paper、1=rock、2=scissors`。车流量数据的导入命令见下文。

```bash
# 课堂机器（macOS/Linux）：先按 data/README.md 把压缩包放进 DataSet 暂存区，再导入
uv run python english/scripts/fetch_rps.py \
  --archive /workspace/DataSet/yolo/Rock-Paper-Scissors.v1i.yolo26.zip --class-names paper rock scissors
```

Windows 上在仓库根同步一次环境，再用启动器打开 JupyterLab：

```powershell
uv sync --locked --default-index https://pypi.org/simple
uv run python .\english\scripts\fetch_rps.py --archive C:/Users/will/Downloads/Rock-Paper-Scissors.v1i.yolo26.zip --class-names paper rock scissors
.\start-notebooks.ps1 -Language zh-CN -Module detection
```

已导入数据时无需再次导入，脚本拒绝合并或覆盖现有目录。选择根环境内核，逐格执行。中文输出写入 `02-cv-object-detection/outputs/`，英文输出写入 `english/02-cv-object-detection/outputs/`。

手势实验与车流量实验共用同一个内核，环境细节见[环境准备](../docs/environment-setup.zh-CN.md)。

手势实验默认 10 轮、320 像素；车流量实验默认 5 轮、320 像素（数据大一个数量级）。设置 `COURSE_EPOCHS=1` 可做全部正式训练数据的一轮实际运行与测试评估；`COURSE_SMOKE=1` 则改用 COCO8，只验证管线。两者不要混为默认轮数的结果。

保存的实跑结果来自 Apple Silicon Mac 上的 MPS 设备，NVIDIA CUDA 尚未验证。Ultralytics 会用 `seed=42`
打开「仅告警」的确定性开关，但 MPS 上的自动微分算子 `index_put_with_accumulate_mps` 没有确定性实现，
因此重跑与记录成绩只在整体上一致，不保证逐位复现。

预期输出的文字摘自实跑记录，图片位于 `assets/`。重跑后可在仓库根目录刷新：`uv run python scripts/embed_expected_outputs.py --module 02-cv-object-detection`。

## 车流量统计案例

[车流量统计 Notebook](notebooks/02-yolo26-vehicle-counting.ipynb) 使用 [vehicle-counting-rtvul / vehicle-counting-tksu5 v4](https://universe.roboflow.com/vehicle-counting-rtvul/vehicle-counting-tksu5/dataset/4)（CC BY 4.0，5 类车辆），从检测计数走到“跟踪 + 过线判定”的车流量统计。数据集统一存放在仓库外的 DataSet 暂存区（课堂镜像 `/workspace/DataSet/yolo`），导入到 `english/02-cv-object-detection/data/`，与手势数据同目录约定，中英文共用只读数据。

完整实跑结果（真实训练与跟踪输出、逐单元预期输出、图片）见[车流量统计实跑报告](lessons/05-vehicle-counting-run-report.md)。

```bash
# 课堂机器（macOS/Linux），仓库根目录
uv run python english/scripts/import_vehicle_counting.py --from-staging
```

Windows 上在仓库根 `uv sync` 之后：

```powershell
uv run python .\english\scripts\import_vehicle_counting.py --from-staging
```

跟踪依赖 `lapx` 已锁定。`COURSE_SMOKE=1` 只检查 COCO8 检测链路，不跑车辆视频。设置 `VEHICLE_CHECKPOINT` 指向已有的 `best.pt` 可跳过训练；同一训练目录须保留 `args.yaml`。不指定时默认训练 5 轮。自选视频设 `TRAFFIC_VIDEO`，默认合成片只用于验收，不代表实路。

[本次实跑报告](../english/reports/vehicle-counting-v2-executed.json)：合成片总数 6 辆匹配；方向真值 4／2，预测 5／1，方向未通过。

## 配套讲义和数据专题

- [CV 总览](lessons/01-cv-overview.md) · [CNN 基础](lessons/02-cnn-basics.md)
- [YOLO26 理论](lessons/03-yolo-theory.md) · [YOLO26 实践检查清单](lessons/04-yolo-practice.md)
- [车流量统计实跑报告](lessons/05-vehicle-counting-run-report.md)

[VOC / COCO / YOLO 转换与小土堆查看器](dataset-formats/README.md)是平行专题，训练直接读取 YOLO 导出。完整来源、许可、哈希、划分见[数据集指南](../docs/datasets.zh-CN.md)。

## 历史对照

原 [PaddleYOLO / YOLO11 Notebook](notebooks/01-yolo11-rock-paper-scissors.ipynb) 保留在 `notebooks/` 里作为课程原件对照，它依赖仓库外的 PaddleYOLO 工程（`yolo11_*_600e_coco.yml` 等配置、Linux 路径与旧数据包），因此只读、从不执行，也不参与中英配对：`scripts/check_parity.py` 的 `HISTORY_IN_NOTEBOOKS` 与 `ONE_SIDED` 记录了这一处理，`english/scripts/execute_and_save.py` 与 `english/scripts/verify_saved_outputs.py` 都把它排除在执行与产出校验之外。[历史理论](archive/lessons/03-yolo-theory.md)与[历史叶病虫害实践](archive/lessons/04-yolo-practice.md)仍在 `archive/lessons/`。
