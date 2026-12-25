# ReID2 三演员槽位

仅在本地样本模式且关闭外部轨迹上报时启用。未配置人脸库的旧场景继续沿用原有发号方式。板端使用 aibox-pipeline.service 的独立环境配置，流地址不随代码分发。

| 配置 | 本次取值 | 含义 |
| --- | --- | --- |
| AIBOX_ACTOR_GALLERY | /var/lib/aibox/pipeline/actors/gallery.tsv | 只读注册库，进程启动时加载一次 |
| AIBOX_ACTOR_SCORE | 0.40 | 每人最相似的三张注册照的余弦均值下限 |
| AIBOX_ACTOR_MARGIN | 0.10 | 最佳演员领先第二名的最小分差 |
| AIBOX_OSNET_CAMERA_PAIRS | 0 | 1 为按身份及机位保留一对互补人体特征 |
| AIBOX_ACTOR_BODY_GALLERY | /var/lib/aibox/pipeline/actors/body.tsv | 可选，每位演员 14 份经核对的多视角 OSNet 样本 |
| AIBOX_ACTOR_BODY_CALIBRATION | /var/lib/aibox/pipeline/actors/calibration.txt | 可选，三行线性评分权重，最后一列为偏置 |
| AIBOX_OSNET_ENROLLMENT_DETECTION | 0.85 | 普通新号入库的高置信度条件，另允许有足够位移的合格人体 |
| AIBOX_REID_DISPLAY | 1 | 仅显示人体及手势目标，隐藏置信度低的未确认框 |
| AIBOX_TRACE_BOXES | 1 | 评测时记录帧及轨迹，长期运行可关闭以减少日志 |
| tracking/reid_policy.txt 中的 embedding_history | 3 | 仅本次板端实验修改，原项目默认值 32 |

注册库为无表头 TSV，每行依次是数字槽位、标签、空格分隔的 512 维归一化浮点向量。H、K、T 分别对应 1、2、3，每槽至少三份。已指定路径但库内容不合格时，启动日志显示 ready=0，仍保留固定号并暂停人脸落盘。未知人脸只做临时比对，未命中不写 best_face。人体图库不持久化，重启时清空。

新轨和存疑轨优先获取 ROI。按脸框覆盖比例及相对头部位置选择唯一轨迹，归属不清时等下一帧。无可靠人脸时原人体逻辑可以先给号，晚到的人脸可纠正它。人脸确认后不再使用人体特征重新分配该轨迹的编号。已确认身份仍可贡献人体模板，采集期内用无遮挡且接近确认帧的样本建立模板，后续样本通过原学习门槛。普通新号从 P4 起，人体检索仍可以复用已有可靠人体模板的演员号。

同镜共现的两个轨迹争同一演员时，可靠人脸优先于仅靠人体的占用。两个可靠人脸按该轨迹的最高人脸得分竞争，平分保留原占用者。低分重复轨维持临时状态，不再分配另一正式号。该判据无法单独排除只出现一次的倒影。

## 循环播放

板端 reid_policy.txt 设 gallery_ttl_seconds=0，普通模板在进程内不因闲置时间过期。撤销错误归属时可回收空身份，到达 4096 个身份的容量限制时仍可淘汰非活跃身份。重启只加载静态注册库。普通身份最多 20 份模板，每条轨迹最多贡献 3 份。相似度达到 0.985 的近重复样本仅在质量更好时替换对应视角。轨迹结束时，无遮挡的最佳候选再过一次学习门槛。短期历史 3 份与身份库分开管理。

板端 top_k=1，普通复用、单样本复用、学习下限分别为 0.80、0.84、0.82，候选分差 0.02，不确定带宽 0.15。普通新号要求至少两份一致样本，观察跨度至少 2500 ms，已有身份最相似视角低于 0.65。撤销绑定后按新观察重新计时，等待完整的 pending_timeout_ms（板端 5000 ms）才能建号，期间允许复用和人脸确认。检测器门槛 0.30，人体预检最低宽高为 24 × 42，置信度下限 0.45。待定、存疑、已绑定采样间隔分别为 200、400、450 ms。

最新结果见[两轮回放报告](LOOP.md)。

用 fit_actor_body.py reviewed.npz calibration.txt 从人工核对的正背面及其他人员样本生成可选的演员评分参数。输入格式见脚本头部。标定和回放采用同一批固定视频，不能由此推断新工厂或换装后的表现。勿将注册照、特征及标定文件提交到仓库。

用 score_tracks.py cnn.log truth.csv 逐帧评测可见区间，轨迹换人时要分段标注。漏检、临时号和错号都计失败。完全漏检需另标空轨迹。worker 只统计取得普通号的覆盖率，需另核对同一人的跨镜编号与重复回放新号。

## 回归

在具备项目构建依赖的 Linux 工作区，按 tests/README.md 配置 BUILD_TESTING=ON 后执行。

```bash
cmake --build build-tests -j4 --target actor_face_test actor_body_test track_manager_test preview_pacer_test
ctest --test-dir build-tests --output-on-failure -R '^(actor_.*|track_manager|track_replay|track_uplink_16dec|preview_pacer)_test$'
python3 tests/face_reid/20261220_actor_slots/audit.py "$RUN_DIR/cnn.log"
```

actor_face_test 验证图库异常、Top3 评分和重叠人体框归属。actor_body_test 覆盖固定号、撤销、容量及互补样本。actor_replay_test 通过模拟 GStreamer 信号验证初见发号、跨镜复用、两种回包顺序的互斥、未命中不落盘和晚到人脸纠正。

### 单镜交叉复核

本地演员模式下，若同帧两框 IoU 大于 0.05，或垂直范围相交且水平中心距小于 1.5 倍平均框宽，TrackManager 提高 OSNet 采样优先级，最后一次靠近后继续复核 4 秒。沿用每路每帧最多提交一个目标的异步调度。复核期间 IoU 达到 0.30 的样本跳过身份学习。

切换要求最近两份一致样本来自靠近后，晚于最近确认的人脸，且通过 ActorSwitch 和演员图库匹配。目标槽位已被同镜另一条轨迹占用时，双方必须互相指向对方，并且对比交叉前的清晰特征后，交换分配比原分配有足够优势。没有双方参考时不强行交换。空闲槽位允许单轨迹纠正。该分支依赖已加载的演员人体标定，普通工人继续沿用已有流程。纠正只改变本地身份，保留原始 ByteTrack 编号。actor_replay_test 覆盖无交叉时保持人脸锁定、单次冲突不切换、连续两次确认后纠正。

165 板服务启用 `AIBOX_REID_PREVIEW_PACING=1`。此项默认关闭，仅用于已验证无 B 帧重排的标注预览。每个客户端从首个关键帧开始，按编码帧到达速率逐步建立约 800 ms 缓冲，调度上限为到达后 1400 ms。此上限不含网络和浏览器延时。仅调整预览时间戳和发送节奏，不改变推理帧顺序或推理时间戳。回放与浏览器实测见 [LOOP.md](LOOP.md)。

audit.py 读取单次运行日志，只汇总槽位绑定、改号及冲突。它检查普通新号占用保留号和人脸确认后发生人体重新发号等异常。没有人脸命中时必须单独检查 face_binds。没有真实身份标注时，这些统计不能估算识别准确率。参见[互补模板对照](pairs/README.md)。
