# 165 板 12 路稀疏光流验收

2026-12-26，运行编号 `run-nl4jw0mn`。两组共 12 路 1080p，PPE4 MOT17、Light、SCRFD-M 拼图、官方 ByteTrack 与三路 SigLIP2，双 HTP Burst。光流有效期 350 ms，异步检测结果读取期限 250 ms，顶部扩边保持 1/8，逐帧坐标日志关闭。

## 构建与验证

- 本地源码上传后在板端 Release 构建两个插件，核对 151 个输入文件。GStreamer 工厂检查及 `run_privacy_tests.sh --flow` 通过，覆盖拼图、元数据、借用输入、调度、GPU 模糊、位移、空帧、代次切换及过期。未启用的 ArcFace 代码有一条枚举类型编译警告，检查插件时出现 Mesa 设备探测提示。实流确认 GPU 导入及 12 路光流工作。
- 正式安装两份动态库并更新 80 号常驻配置，核对[插件与模型配置](runs/01_formal/logs/prod.sha)、[服务文件](runs/01_formal/logs/units.sha)和[实际加载顺序](runs/01_formal/logs/units.txt)。本地运行目录下的二进制受 Git 忽略规则限制，交付前应从配套源码重新构建或单独打包。
- 使用 [watch.py](scripts/watch.py) 在板端采样，使用 [analysis.py](scripts/analysis.py) 汇总。120 秒计入 13,751 帧，12 路平均 9.55 FPS，最长间隔约 342 ms，RTSP 发布队列丢帧增量为 0。人脸异步队列淘汰计数增量为 765。没有新增人脸推理错误，仍未达到稳定 10 FPS。
- 每路前两个 500 帧窗口均观测到补偿，总计 22,737 框次。统计窗口从插件启动计数，与 120 秒测量窗口独立。参考[汇报版](runs/01_formal/results/GPU_Flow_12ch_live.html)、[逐路数据](runs/01_formal/results/P-channels.csv)与[汇总指标](runs/01_formal/results/formal_metrics.json)。

## 仍需验证

四轮探测完成前 5 秒平均 8.47 FPS，随后 5 秒平均 9.85 FPS。未修改微服务，尚未验证探测错峰后的因果变化。未做全部 CTest、云端联调、浏览器呈现延时、长期稳定性或逐脸隐私覆盖验收。关闭补偿及配置核对步骤见 [systemd 清单](../../../scripts/systemd/README.md)。
