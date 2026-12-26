# 165 板四分类 PPE 验证

## 模型与数据契约

统一 RTSP 快照的 PPE 使用 `tracker_ppe_mot17_w8a16` 和 `tracker_ppe_rgb_centre`。算法与模型两个 ppe.txt 需同时切换。模型、标签和张量契约位于 `data/models/tracker_ppe/`。BIN SHA-256 为 `1c264853f4492975abbfe528725346b0419da27d5ac96c4066adc944001b1aea`。

- `qtimlvconverter` 使用 GLES、centre、regular，输出 NHWC 1×640×640×3 UINT16。像素码值为 RGB 字节乘 257，输入 scale 为 1/257，offset 为 0。图内执行除以 255 和通道归一化。转换器不重复设置 mean、sigma。
- `qtimlqnn` 后使用 `yolox-ppe-gesture1121`，输出 1×8400×9。类别顺序为 human、white_hat、white_cloth、gesture。人体和手势互斥，置信度 0.50，NMS IoU 0.30。
- 相同解码器也服务旧版 PPE，不能根据解码器名称单独决定色序。Light 和旧 PPE 保留 top-left、reverse。恢复旧模型时需配套恢复算法和模型快照。

## 验收范围

165 原生构建通过。CTest 的 yolox_input、ppe_gles_input、nv12_overlay、ppe_gesture_postprocess、ppe_head_postprocess、light_postprocess 六项通过。额外的 GLES 300 张量及 11 次 flush、qtivoverlay 90 帧、隐私回归及 GPU 62 个掩膜测试通过。对照正式 Pipeline、Weston 与 6 个常驻覆盖文件，实际加载路径、顺序和文件摘要与 scripts/systemd 基线一致。

双 HTP Burst，PPE 在 1，Light 在 0，SCRFD 按组分别在 1 和 0。正式服务加载官方 ByteTrack。两版各观察 120 秒，12 路 AI 每 5 秒均有字节增量。RTSP 输出日志各路均值取平均为 9.53 → 9.86 FPS，运行时段不同。未做整机打包、云端或浏览器全链路回归。

200 张四分类测试图按 IoU ≥ 0.50 一对一匹配。cam-008 人体命中 13 → 38 / 43，其余测试图 848 → 829 / 978。白帽和白衣 F1 分别变化 −1.35 和 −3.16 个百分点。559 帧历史回放的人脸中心命中为 178 → 195 / 209。cam-008 画面边缘与 cam-011 移动时仍存在局部漏遮，检测命中不能替代视频隐私验收。
