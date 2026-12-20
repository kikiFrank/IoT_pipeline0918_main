# 165 PPE DMA-BUF 直通与七路断流验证

2026-12-20，板端 UTC。结论为压测未通过。生产保持原三槽实现，实验路径默认关闭。未引入 Wrapper，未更改 GPU 标注和相机配置。

## 实现与范围

- PpeGlesInput.cpp 的 DirectFrame 在原 GstBuffer 上校验单 FD NV12，记录设备、inode、尺寸、步幅与偏移。探针不替换输入，不复制像素。未验证驱动内部是否复制。
- RtspReconnect.cpp 在保留 VPU 的前提下，于解码器 Flush 前协调共享转换器。实验开关 AIBOX_PPE_DIRECT=1 仅供隔离测试，生产禁止开启。默认仍使用 StageFrame。
- 最后一版在解码队列入口丢弃新帧，串行处理并发重连，等待 PPE 350 ms 无新提交，再获取每个同步转换器的 sink stream lock。以现有 caps 重新调用 QTI 的 set_caps 触发引擎重建。该方式依赖当前插件实现，没有独立的 Surface 销毁回执。静默窗口不证明所有下游 GPU 工作完成。两组都会短暂停帧。
- 未改系统库。工作区与板端构建目录保留实验源码。临时 systemd 配置已移除。

## 结果

在现有 12 路 192.168.50.140:8556 输入中，每轮按 CNN PID 和两端地址选择 7 条独立 TCP 会话，主动断开并检查同 PID 重连、日志和 KGSL。不同轮的七路组合可以不同。未中断外部源站服务。

|版本|运行目录|结果|
|---|---|---|
|下一帧重建|run-3sztsi53|7 路重新上线但出现 4 条 GPU PAGE FAULT，线程 51650 为 q_inf_ppe_detec。首轮脚本在 degraded 时提前退出，后续由运行日志复核|
|提前重建|run-dph30g0s|首轮恢复用时 15.85 秒，第二轮出现 3 条 GPU PAGE FAULT|
|合并排空并暂停入口|run-1vn5agwv|前三轮恢复用时 15.83、19.96、21.01 秒。第四轮出现 3 条 GPU PAGE FAULT，压测中止。每轮两组各重建一次，主要排空等待约 1.09–1.16 秒|

第三版 PID 58284 的线程 58398 属于 qfo_g0:src。故障地址 40708FD580 落在 KGSL 报告的已释放 cl_buffer_map 区间。不能据此证明唯一根因是 FD 缓存，也不能断言由某个特定 OpenCL 模块释放。进一步验证应按 DMA-BUF 身份关联 GLES、OpenCL 与标注的导入和释放时序，并在隔离环境中逐项对照。没有进行长稳验收。

板端编译、ppe_gles_input_test 和真实 GLES 300 帧、11 次 Flush 测试通过。独立测试不包含多路 OpenCL 与标注并发。

回退后 run-mihsbypd 为 ready，12 路都有 AGG 进度，两组恢复 PPE_GLES_COPY。生产主程序 SHA-256 与原始备份一致，为 fa38169828f2131705896ac2d95bd9d0bd8b76e06c29a0b981670c0aabf22927。故障记录保存在工作区 output/ppe_zero/faults.txt、events3.txt、stress3.log。板端备份位于 /home/ubuntu/ppe-zero-1220。
