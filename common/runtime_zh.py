# 集中维护中文课件的运行说明，避免同一个模式在不同课里叫法不一。
"""Localized runtime cell for the Chinese course."""

# 小样本用来确认流程能运行，不能拿它的结果评判模型好坏。
SMOKE_RUN_LABEL = '小样本流程检查；产物单独保存'


def runtime_cell(package, expected, epochs_override, *, label=None):
    run_mode_label = label or (f"通过 COURSE_EPOCHS 指定的 {epochs_override} 轮流程检查"
                      if epochs_override else "课堂默认训练参数")
    runtime_source = (
        'import sys\nfrom importlib.metadata import version\n'
        'from IPython import get_ipython\n'
        'get_ipython().run_line_magic("matplotlib", "inline")\n'
        'assert sys.version_info[:2] == (3, 12), "请选择项目的 Python 3.12 内核。"\n'
        f'assert version({package!r}).split("+")[0] == {expected!r}, "请选择项目锁定的运行环境。"\n'
        'print("Python：", sys.version.split()[0])\n'
        f'print({package!r} + "：", version({package!r}))\n'
        f'print("运行模式：", {run_mode_label!r})')
    return runtime_source

def detection_run_label(kind, *, replay=False, train_images=None, epochs=None, model_name='YOLO26'):
    if kind == "paddle":
        return ("回放已完成的 Paddle CPU 六轮实跑与测试" if replay
                else "Paddle CPU 六轮训练与测试")
    if kind == "ultralytics":
        return f"RPS {model_name}：训练图 {train_images} 张，{epochs} 轮"
    if kind == "ultralytics_yolo11_display":
        return "展示 Ultralytics YOLO11n 实跑结果，不在 Notebook 里重训"
    if kind == "vehicle_replay":
        return "重载已有车辆权重，重新测试并验收视频统计"
    if kind in {"vehicle_smoke", "rps_smoke"}:
        return "仅 COCO8 链路检查，不输出正式目标检测成绩"
    return None
