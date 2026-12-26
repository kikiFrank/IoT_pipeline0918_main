# GPU 稀疏光流实流回归

在板端使用与正式服务同一份源码编译 `qtifaceinfer` 和 `faceblur`，执行 `sh plugins/qtifaceinfer/tests/run_privacy_tests.sh /opt/aibox/pipeline/build_unified/lib --flow`。这项测试不会改变正式开关。正式部署需要同时更新两个插件及 [80-face-atlas.conf](../../scripts/systemd/aibox-pipeline.service.d/80-face-atlas.conf)。

## 2026-12-26 12 路实流

见 [本轮验收记录](20261226_release/REPORT.md)。在独立的空目录中运行下列命令，脚本来自 `20261226_release/scripts/`。

1. 板端运行 `python3 watch.py P 120`。监测器向本机 MediaMTX 建立 12 个 RTSP/TCP 订阅，不保存原始图像。要求 12 路 cam-001-ai 至 cam-012-ai、H.264、90 kHz RTP 时钟、CNN 与 SigLIP2 两个 Worker、可读的 KGSL 统计和 MediaMTX 路径接口。
2. 将 `P.json` 和 `P.log` 带回分析机，在同目录执行 `python analysis.py P`，需要 NumPy。固定 5 秒窗口按 120 秒统计。检查进程是否稳定、所有路径是否持续增长，以及输出间隔、异步人脸结果年龄、积压与推理错误。
3. 复核运行目录内的 `cnn.log`。检查每路的 `FLOW_READY`、`PRIVACY_GPU` 和 `FLOW_STATS`。对含有移动人脸的流应有对应补偿计数，连续缺少来源时间或模糊插件异常需要单独定位。观察实际 AI 视频，记录未覆盖与错误遮挡，不能用计数代替隐私效果评估。

正式版记录 500 帧汇总，实验版逐帧诊断的耗时分位数不适用于正式汇总。测量位置在板端 RTSP 输出，网络、浏览器和终端显示需另测。
