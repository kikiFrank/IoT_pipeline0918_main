# RTSP、编解码、多路 Pipeline、VPU：测试结果与故障归因

> 本仓库历史实测来自 2026-11-02～11-03 的四路编解码/传输验收，原文和实验输出已整理后删除；16 路分组/VPU 样例为旧仓库 2026-07 的历史实验。所有路数和性能结果都要标注拓扑，不要当作芯片能力保证。

当前 12 路配置、canonical_raw 的帧率协商及历史板端观察分别见 [统一拓扑](../architecture/pipeline_topology.md) 和 [验收记录](../validation/README.md)。

## 1. H.264 / H.265 和 RTSP TCP / UDP 是两组独立配置

现役 `stream.encoding`：`h264` 或 `h265`，省略时默认 `h264`；H.264 分别由 `rtph264depay/h264parse/v4l2h264dec`，H.265 由对应 `h265` 组件解码。非法 encoding、显式 decoder 不匹配应明确报错；可同时让不同 camera 使用不同 codec，**下游仍须满足同组 NV12/caps 契约**。

`rtsp_transport` 缺省 `tcp`：

- `tcp`：RTP/RTCP interleaved；严禁把任意网络 TCP 连接算作 Pipeline 的 RTSP 连接。
- `udp`：UDP 单播。源码曾通过指定单一协议并设置 `rtspsrc timeout=0` 禁止该属性触发的 UDP→TCP retry；**不代表 UDP 网络故障自动恢复**。
- `auto`、`udp-mcast`、大写 `UDP`、空值等在 2026-11-02 的当前配置验收中被拒绝；不要悄悄 fallback 到 TCP 后报告 UDP 成功。

核心测试技巧不是保存 367 行脚本，而是判断**哪个进程、哪一条 RTSP SETUP 协商了什么**：

```text
源预检(ffprobe/ffmpeg) → Pipeline独立启动 → 绑定pid
→ /proc/PID/fd 关联 socket → 采集该连接 SETUP 请求/响应
→ 分析 Transport: RTP/AVP/TCP 或 RTP/AVP/UDP(client_port/server_port)
→ 再验证实际四路视频流/模型/输出帧 → 断开重连/干净关停
```

历史脚本 `tests/rtsp_transport_acceptance.py`（已退役，方法已归档）的负向验收实际使用了 TCP-only 上游（返回 `461 Unsupported Transport`），确保失败后**没有假装以 TCP 成功**。外部 tcpdump 会采到其它进程，必须与 `/proc/PID/fd` 和 socket 表做归属匹配。测试初期曾因应用内 GST_DEBUG 过量导致编码侧停顿或诊断断言；最后使用低干扰日志与外部抓包完成验收。**那次编码停顿原因未定位**，不能写作已经修复。

### 历史实测矩阵（2026-11-02）

| 场景 | 当时结果 | 范围边界 |
|---|---|---|
| PPE/Andon 原四路 H.264/TCP | 实际解码/输出、客户端重连与 NULL 通过 | 对应当时真实/隔离 fixture |
| PPE H.264/H.265 各两路 | 每路输出 codec 与输入对应，四路通过 | 混合编码不等于混合所有分辨率/caps 都可接入 |
| PPE/Andon 四路 H.265 | HEVC 解码、输出、重连通过 | 浏览器直接播放 HEVC 未验收 |
| H.264 UDP（独立 fixture） | 四路 UDP 传输、暂停后恢复、干净停止通过 | 不表示现场所有 RTSP 服务支持 UDP |
| 用户指定的四路 H.265 UDP | 连接/协商、四路输出和重连通过 | 四路短测，不是长时稳定性承诺 |
| TCP-only 服务器拒绝 UDP | 预期失败，未 TCP fallback；清理成功 | 负向用例不是功能异常 |
| 旧 YOLO26 12 路 H.264 回归 | `open /dev/video32: ENOMEM`，驱动 `max limit 32`；**未通过** | 后续四路修复验收不能冒充十二路也修复 |

## 2. 媒体源声明错误与 colorimetry/caps 坑

某批真实 HEVC/H.264 输入的 color primaries/transfer 声明不完整，进入 `v4l2h264dec`/`v4l2h265dec` 前协商失败；当前方案在**parser 后**对选定流使用官方 `capssetter` 进行 `colorimetry=bt709` **元数据声明覆盖**，使该板端独立硬解和四路串联恢复。注意：

- `capssetter` **不做** BT.470BG→BT.709 的像素颜色空间转换，也不证明相机真实色彩符合 bt709。灯色模型分类误判与真实色彩规范需另验。
- 旧键 `h264_colorimetry_override` 仅 H.264，通用 `colorimetry_override` 适用于 H.264/H.265；值冲突或跨 codec 错用应报明确错误。
- TimeMux 的 `strict` 模式对后续输入要求与首路 caps 可交；如果不仅色彩不同，分辨率、内存类型、位深、帧率也不同，可能还需要真正的像素转换或分组，不是无限放宽 caps。
- 不要只看 `ffprobe` 结果就断言 `gst-launch` 能稳定解码，**媒体源可用→硬件 decoder 接受→mux 可聚合**是三次不同验收。

最小排查：

```bash
ffprobe -v error -show_entries stream=codec_name,width,height,color_space,color_transfer,color_primaries \
  -of json 'rtsp://<现场源>'
gst-inspect-1.0 v4l2h264dec
gst-inspect-1.0 v4l2h265dec
# 需结合真实 GstCaps、probe、decoder 错误日志继续定位；以上只读命令不能证明已完成接入
```

### 多路共享推理后如何检查色彩描述

TimeMux 仍须检查共享链的分辨率、格式和内存兼容性。每帧通过 `source_raw_caps` 持有来源描述。[StreamDemux](../../plugins/aiboxstreamdemux/gstaiboxstreamdemux.cpp) 的 paired 路径返回来源 CAPS，普通路径复制协商结果后按来源更新色彩字段，避免继承首路的值。

```cpp
if (colorimetry)
    gst_structure_set(target, "colorimetry", G_TYPE_STRING, colorimetry, nullptr);
else
    gst_structure_remove_field(target, "colorimetry");
```

回归时交替输入色彩描述不同和缺少该字段的流，逐输出 pad 检查首帧前 CAPS、切换后的更新及编码持续性。先查 [FrameMeta 引用与 ABI](../architecture/data_contracts.md)，再分别验证叠框、时间戳和客户端帧率。

## 3. 旧仓库 16 路 group 性能：有实测，不能外推

**2026-07-14 实验条件**：16 路 H.264 硬解、两阶段 YOLO、GLES、mosaic record，60s，固定探针；比较 `max_group_size=4/2/1`（分别 4/8/16 组）。

| p50 指标 | group=4 | group=2 | group=1 |
|---|---:|---:|---:|
| Decode FIFO | 909 ms | 1007 ms | 796 ms |
| PRE-YOLO（mux 队列等待） | **982 ms** | **1639 ms** | **1801 ms** |
| YOLO（converter→stage2） | **58 ms** | **1037 ms** | **1136 ms** |
| POST latest | 1.7 ms | 6.2 ms | 7.2 ms |
| E2E（当时特定口径） | 968 ms | 2051 ms | 1939 ms |
| E2E + PRE | 1950 ms | 3690 ms | 3741 ms |
| CPU avg / RSS peak | 105% / ~388MB | 133% / ~523MB | 125% / ~660MB |

对照 1cam：PRE≈**0.35 ms**、YOLO≈**30.4 ms**。该轮实际发现“组数更多→HTP/推理链争用加剧，PRE 排队更重”，当时每组 4 路最好。**不能让这组旧数据替代当前模型、SDK、编码和业务负载的压力测试。**

历史测量陷阱：Encode FIFO p50 `4.7/5.9/6.8s`、1cam≈`10.1s`，却与 POST 几毫秒并存，**未排除** filesink 反压/PTS 配对和测量口径问题；不应写作“硬编本身耗时 10 秒”。1cam 的 `latency_expected_cams` 留在 16 导致 E2E Mosaic 无样本，说明指标不仅要报告数字，还要报告采样数和测点含义。

## 4. 旧样例 VPU 软限制和硬限制（不是现役设备容量认证）

**旧官方 MP4 拓扑**：N 个 decoder + **1 个全局 encoder**，合计 `N+1` 会话，驱动日志曾明确提示 `max limit 32`。同一测试矩阵经重启后把素材从 1080p 改成 640×480 H.264：

| N | 会话预算 | 1080p | 640×480 | 结果解读 |
|---:|---:|---|---|---|
| 16 | 17 | 成功 | 成功 | 样例稳定基线 |
| 24 | 25 | 失败 | 失败 | VPU buffer `Cannot allocate memory`、GDSC -110 |
| 30 | 31 | 失败 | 失败 | Failed to process frame / 资源失败 |
| 31 | 32 | 失败 | 失败 | 尚未超过会话硬限制却已失败 |
| 32 | 33 | 失败 | 失败 | 超过会话硬限制 |

**证伪**：降分辨率不能修复该轮 N≥24 的失败。硬件会话池 32 也**不等于**能稳定开 31 路；VPU 固件、电源域、硬件内部缓冲与编解码同时占用会形成更早的软限制。仅见 `ENOMEM` 不能归因于用户态 RAM 泄漏（当时 `MemAvailable` 仍超过 31GiB）。

另一个**无效实验**：文件后缀 `.mp4`，实际封装 WebM、编码 VP9，而样例固定 `qtdemux → h264parse → v4l2h264dec`；解析错误不可作为 VPU 容量样本。必须先 `ffprobe` 校验实际 codec/container。

## 5. 历史脚本退役结果与方法归档

以下均为历史脚本，已退役并删除，测试方法与关键断言见 [实验逻辑归档](../../tests/EXPERIMENTS_ARCHIVE.md)，不是待执行的清理建议：

- 原 `tests/codec/run_acceptance.py`：负向配置错误码、独立 fixture、四路 codec 匹配、重连、生产配置 hash 不变、NULL 关闭。
- 原 `tests/codec/run_real_andon.py`：历史四路 HEVC 真实流/120s；先验证真实源，并限制结果的有效范围。
- 原 `tests/rtsp_transport_acceptance.py`：UDP 真协商、TCP-only 拒绝回退、PID/socket 归属、pause/resume 与混合协议矩阵；完整现场包装已删除，不再作为当前专项回归入口。
- 原 `tests/codec/recover_idle_vpu.sh`：强制重载 `iris_vpu` 属于人工维护方法；保留先无 Pipeline、无 `/dev/video32/33` 占用、refcnt=0 的前提，不保留普通测试脚本。
- 原 `tests/{probe_rtsp_sources.py,probe_rtsp_transport.py,summarize_rtsp_pcap.py,inspect_rtsp_tcp_capture.py}`：源隔离、网络归属与抓包重组方法已归档。

当前保留的测试入口见 [测试索引](../../tests/README.md)。后续新增协议或 codec 验证按功能建立任务目录，依据已归档断言构建适配当次环境的测试；本次删除不代表协议覆盖已由其它自动化用例替代。

### 历史来源

- 整理前文件（已删除）：`docs/H264_H265_Switch_20261102.md`、`docs/RTSP_TCP_UDP_配置切换方案_20261102.md`、`docs/1stage_andon_4cam_20261103.md`、`docs/已知问题后续要深究.md` 及上述历史脚本；可在本仓库 `b993627` 查阅。
- 旧仓库历史来源（非本仓库当前路径）：`IoT_pipeline_0918` `486d0c3` 的 `plan/session_handoff_20260714_group_latency.md`、`plan/vpu_ceiling_mp4_20260715.md`、`plan/INDEX.md`。

## 6. TimeMux 跳空路调度与专项回归方法

**现役源码审阅**：`plugins/aiboxtimemux/gstaiboxtimemux.cpp` 中，每个 sink pad 只保留一个 `latest_buffer`；新帧覆盖尚未取走的旧帧，因此这不是无损队列。scheduler 从 `next_slot` 起按实际 slot ID 扫描，只选 `!eos && !flushing && has_buffer` 的输入；找到即取帧，再将 `next_slot` 推进到该 slot 的下一位。空路不会在轮询时各等待 200 ms。只有一轮扫描均无可用帧，才进行一次最长 `wait_timeout_ms` 的条件等待，醒来后重扫；源码初始值是 200 ms。该轮转只约束**当时有帧的输入的选择顺序**，不承诺各路等量输出、PTS 同步或 batch 同步。

EOS 处理以 `all_sinks_eos()` 判断所有当前 sink pad；单路 EOS 不应阻断仍有帧的其他路。这是源码行为描述，**没有在本次整理中运行板端 RTSP/TimeMux 回归**。

资料包所述旧仓库 `IoT_pipeline/test/timemux/README.md` 的 `rr/skip/eos/rtsp` 方法可作为新任务测试设计：三路均有帧时检查轮转；一路短暂出帧后变空时检查另两路持续输出；一路提前 EOS 时检查其余路；最后用隔离 RTSP 源复现。旧测试文件和运行结果未在本次工作区取得，**测试名称、历史通过状态仍待原仓库核对**。若后续增设回归，按 [测试目录规范](../../tests/README.md) 在对应功能任务目录保存脚本、日志和报告。

## 7. 165 十路 WSL 回放、换源与测帧

- **先从 165 实拉源流。** 原 QNN 补丁 A/B 中，标注 RTSP 合计为 34.45 / 34.13 FPS，推理 P95 已从 26.35 ms 降到 16.71 ms。换 WSL 源后，从 165 同时拉十路主码流并按墙钟计数 18 秒，各路实收 20.00–20.06 FPS。保持相同输入再做补丁 A/B，标注输出变为 54.70 / 84.20 FPS。复测分开记录源端发布、板端实际收到的源 FPS、逐路推理进展和标注 RTSP FPS，浏览器呈现间隔与掉帧另测。记录模型和插件摘要、预热与采样时长、两轮起始板温。循环视频起点随流推进，单路小幅差异需按原片对齐复核。
- **用稳定 ID 做映射。** 迁移时保留了模拟器 UI、23 条相机记录及其引用的 23 个视频文件。WSL 实验只开十条主流，其他 13 路停止。验收时，板端 `cam-001` 至 `cam-010` 对应 WSL `cam-052` 至 `cam-061`，第 10 路始终对应 `cam-061`。页面按名称排序时，视频 10 可以显示在视频 1 后面。换源以 ID、路径和实际画面为准。原有 41 模拟器保留独立运行。
- **分段确认 LAN 和 WSL NAT。** 本次模拟器源码及素材在宿主机 `G:/Visteon/Dec_26/daily_record/12-23/cam_simulator`，本机管理页是 `http://127.0.0.1:9900/`，启动入口是该目录的 `start-local.ps1`。板端接入的是 Windows LAN 地址 `192.168.50.59:8556`，TCP 转发到 WSL 的 MediaMTX。WSL 重启或宿主机换地址后，重新核对监听、转发目标和板端实际拉流。端口通或收到 RTSP `OPTIONS 200` 后，仍需等到视频包持续到达。
- **换源走摄像头更新接口并校验生效快照。** 本次逐路只更改主码流地址。先读回摄像头配置，再检查生成的 `streams/cam-*.txt`、相机输入版本清单和当前 run 的快照。隔离实例若复制 `disabled-cameras.txt`，也要配套复制加载的和当前的 `camera-input-versions.txt`。曾因隔离目录缺版本清单，十路全部处于禁用状态；等每路已有推理帧再启动标注 RTSP 探针，可避免把尚未出首个可解码帧误判为断流。
- **处理重载故障时先看运行状态和内核证据。** 本次较早的换源重载出现 Venus 固件错误，随后 165 重启。日志能定位到板端编解码链路，固件故障的触发原因仍待确认。重启后服务启动曾被 `/run/aibox-pipeline-control/ready` 条件挡住，按正式启动流程进入就绪后恢复十路。不要连续拉起多个实例抢占 VPU，先确认旧进程和端口释放，再检查正式 run 的启动条件、最新帧与标注流。[运行生命周期](../architecture/runtime_lifecycle.md#2-统一-rtsp-启停) · [最终十路验收](../validation/2026-12-23-qnn-sdk-burst.md)
