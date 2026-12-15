# 目标检测：手势检测与车流量统计

中文课程（母本） · [English mirror](../english/02-cv-object-detection/README.md) · [中文总览](../README.zh-CN.md)

**两个应用场景：图片定位，视频计数。** 01 输出手势的框和类别；02 在检测框的基础上用跟踪 ID 判定过线，输出分方向、分车型的车辆数。两个结果的验收标准不一样。

第一次做实验？先看[怎么跑一条样本和读图](../docs/first-lesson.zh-CN.md)。

## 训练和推理时看什么

1. 打开一张带标注的样图，按数据集映射核对类别和框。验证训练、验证、测试划分各自的图片数。
2. 从预训练权重出发，观察定位损失、分类损失和验证 mAP。区分课程短跑和完整训练。
3. 重载本次训练保存的权重，读取 mAP50 和 mAP50–95，并标明是验证还是测试结果。后者综合多个重叠度阈值，对框的位置要求更严。
4. 查看单图预测。每个框有自己的类别和置信度，一张图可以同时出现多个目标。对照真实标注找漏检和误检。
5. 车流量课先数单帧中的框，再跟踪车辆 ID。检查两个方向的过线数之和，并用总过线数除以视频分钟数得到每分钟车流量。

## 新手先区分：分对类、框得准、数得对

分类回答「这张图是什么」，检测还要回答「它在哪里、有几个」。看同一张图时，**漏检**是该有框却没有，**误检**是不该有框却画了框。类别判对了，框偏得太远也不算一次合格检测。mAP50 和 mAP50–95 的区别，可以先从「框的位置要求有多严」理解。

车流量不是把每一帧检测到的框相加。同一辆车可能连续出现几十帧；要先用跟踪 ID 认出是同一辆车，再按过线方向计数。默认演示视频用于观察流程，不能替代真实道路上的评估。正式评估前，要检查同一来源的近似图片或同一视频的相邻帧有没有落到不同划分。

## 从 Notebook 开始

两课都使用 Ultralytics。手势课使用 YOLO11n 和原始 VOC 压缩包；车流量仍是独立的 YOLO26 案例。

| Notebook | 任务 | 重点 |
| --- | --- | --- |
| [01 YOLO11｜石头剪刀布](notebooks/01-yolo11-rock-paper-scissors.ipynb) | Ultralytics YOLO11n | 准备标注、从 COCO 权重微调，在同三张图对照新能力 |
| [02 进阶｜车流量统计](notebooks/02-yolo26-vehicle-counting.ipynb) | Ultralytics 检测、跟踪和过线计数 | 在同一辆车跨帧出现时，用 ID 避免重复统计 |

中间 COCO 标注编号为 1=Rock、2=Paper、3=Scissors；Ultralytics 最终读的 YOLO 标签编号为 0=Rock、1=Paper、2=Scissors。

## 运行

手势课使用 [Ultralytics YOLO11 中文 Notebook](notebooks/01-yolo11-rock-paper-scissors.ipynb) 和[英文镜像](../english/02-cv-object-detection/notebooks/01-yolo11-rock-paper-scissors.ipynb)。转换脚本与训练脚本分别在 `scripts/`；[PaddleYOLO 原讲义加预训练过渡版](archive/yolo11-rps-paddle-original-plus-pretraining.ipynb)只保留备查。

车流量案例用仓库根的锁定环境（`uv sync --locked`），从仓库根准备数据并打开 Notebook：

```bash
uv run python english/scripts/import_vehicle_counting.py --from-staging
uv run python english/scripts/execute_and_save.py --group detection --language zh-CN --notebook 02-yolo26-vehicle-counting
```

`COURSE_SMOKE=1` 仅对车辆 Notebook 用 COCO8 验证流程，不生成真实车流量成绩。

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

跟踪依赖 `lapx`（提供 `lap` 模块）已在检测锁定环境中；`COURSE_SMOKE=1` 时只做 COCO8 诊断并跳过车辆视频。默认演示视频是由数据集真实车辆裁剪合成的短片（每辆车只过一次线，有确定答案），设置 `TRAFFIC_VIDEO=/path/to/你的道路视频.mp4`（Windows 用 `$env:TRAFFIC_VIDEO`）可换成真实视频。计数实现见 `english/common/traffic_counting.py`。

本轮用同一份 YOLO26n 初始权重、同 12 张验证图及同 0.25 展示阈值复跑。每图总数 MAE 从 **1.00 降到 0.83**；各类绝对误差加总后取均值，从 **1.50 降到 1.00**。它们不是同一个量，也不代表独立道路表现。

合成片真值正向 4／反向 2；本轮仍预测 5／1，总数虽同为 6，方向验收没通过。Notebook 保留这个真实错误。自选视频路径不存在会报错；COCO8 诊断跳过车辆视频。用 VEHICLE_CHECKPOINT 指向已有的车辆课程 best.pt 可跳过训练（需保留原训练目录的 args.yaml）。新产物在各语言的 outputs/vehicle-v2/，不覆盖旧实验。

### 新增的两项验收

- 手势 Notebook 用固定权重对比漏检、错类、误报：无手势的环形图案在 1 轮时无框，5 轮时误报 1 个。它是现场生成的负例，不是真实泛化测试。留出集已被看过，不用于反复调阈值。
- 车流 Notebook 只数实际穿越有限线段的轨迹，并画出预测过线时间轴。真实道路视频可配 `TRAFFIC_GROUND_TRUTH` CSV（列 `frame,direction,class`）逐事件核对，不提供标签就只报告预测。合成片 9 秒外推的车流量不是道路测量。正式道路验收按不同录制视频或路段分组，防止近重复帧跨划分。

## 配套讲义和数据专题

- [CV 总览](lessons/01-cv-overview.md) · [CNN 基础](lessons/02-cnn-basics.md)
- [YOLO26 理论](lessons/03-yolo-theory.md) · [YOLO26 实践检查清单](lessons/04-yolo-practice.md)
- [车流量统计实跑报告](lessons/05-vehicle-counting-run-report.md)

[VOC / COCO / YOLO 转换与小土堆查看器](dataset-formats/README.md)是平行专题，训练直接读取 YOLO 导出。完整来源、许可、哈希、划分见[数据集指南](../docs/datasets.zh-CN.md)。

## 历史资料

原 PaddleYOLO 命令见[归档原讲义](archive/yolo11-rps-historical-original.ipynb)。阶段性的 PP-YOLOE+ 实验不属于当前课程。[历史理论](archive/lessons/03-yolo-theory.md)与[历史叶病虫害实践](archive/lessons/04-yolo-practice.md)仍可查阅。
