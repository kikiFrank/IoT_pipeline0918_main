# 旧版 Pipeline 分段时延测量方法

复核日期 2026-11-28。旧实现来自 2026-07-14 十六路分组测量的本地备份。现版对照为 Pipeline `3b613be`。本文保留旧版仍有复用价值的探针、配对规则、运行方法和统计口径。历史分组结果统一留在[多路与 VPU 工程笔记](02_rtsp_codec_multistream_vpu.md#3-旧仓库-16-路-group-性能有实测不能外推)。

## 1. 现版覆盖范围与旧版缺口

| 观测项 | 现版 `3b613be` | 本文保存的旧方法 |
|---|---|---|
| Converter、QNN、Postprocess 单元素耗时 | `AIBOX_STAGE_LAT=1` 启用 sink/src buffer probe。按实际元素输出样本数、均值、最大值 | 现版入口可直接用于拆分节点耗时 |
| Decode、PRE、双阶段 YOLO 全链、Encode | 这些跨测点区间未接入现役时延统计 | 旧版逐路和逐组 FIFO 探针及 CSV |
| Mosaic 录制的 E2E、POST 双口径 | `--record` 仍可启用录制，旧版 MosaicDual 探针和三个时延 CLI 开关已退出当前入口 | 旧版最近到达时间的 min/max 口径及使用边界 |
| 逐样本分位数、分组对照 | 单元素摘要保留聚合值 | 旧版 warmup、采样、稳定退出、CSV 汇总和有／无录制对照 |
| 帧标识、时间戳 | 解码后的队列入口标记 camera_id/frame_id，记录本机 Unix 毫秒供事件关联 | 恢复单调时钟探针时单独记录时刻，用帧标识验证配对 |

现版 `StageLatCtx` 只有一个 `t_in`。每次入口覆盖它，出口读取后清空，因此并发在途的多个 buffer 需要另做配对验证。现版也保留 FPS、帧计数和业务时间戳用于观察链路进展。这里要算耗时，使用两端同一单调时钟的时刻，同时记录配对是否成功。当前业务时间戳在匹配缺失时可以回退到本机时间，适用范围与旧时延探针不同。[现版探针实现](../../src/pipeline/GstPipelineBuilder.cpp) · [退出时输出摘要](../../main.cpp) · [业务时间戳](../../src/detection/CaptureTimestampTracker.cpp)

## 2. 旧版探针位置

入口和出口是插入链路的 `identity` 元素，通过 `signal-handoffs=true` 监听 buffer。图中展示一条输入和一个组的主路径。每路有自己的 DECODE 计时器，每组有自己的 PRE 和 YOLO 计时器，所有录制分支共用一个 Mosaic 编码器。

```mermaid
flowchart TD
    SRC["RTSP → depay → parse"] --> DI["lat_dec_in：解码入口"]
    DI --> DEC["decoder，软解时随后接 videoconvert"]
    DEC --> DO["lat_dec：解码出口，更新本相机时刻"]
    DO --> INQ["raw caps → 每路输入 queue"]
    INQ --> TM["aiboxtimemux → queue_after_mux"]
    TM --> PRE["lat_pre：PRE 入口"]
    PRE --> CQ["第一阶段 tee 推理支路 → q_inf"]
    CQ --> C["lat_yolo_C：PRE 出口，YOLO 入口"]
    C --> Y["双阶段串行推理与视频／结果合并"]
    Y --> D["lat_yolo_D：YOLO 出口，更新本组时刻"]
    D --> OV["qtivoverlay → tee_terminal"]
    OV --> APP["queue → appsink：事件侧分支"]
    OV --> COMP["q_overlay → 按路 demux → 共享 compositor → capsfilter"]
    COMP --> EI["lat_enc_in_mosaic：ENCODE 入口"]
    EI --> ENC["v4l2h264enc"]
    ENC --> EO["lat_enc_mosaic：ENCODE、POST、E2E 出口"]
    EO --> MKV["h264parse → matroskamux → filesink"]
```

| 指标 | 时钟起点 | 时钟终点 | 配对与输出粒度 |
|---|---|---|---|
| DECODE | `lat_dec_in_<camera>`，位于 parser 之后 | `lat_dec_<camera>`。软解时探针在附加的 `videoconvert` 之后 | 每路 FIFO，`_dec_cN.csv`。包含经过这段链路的等待 |
| PRE-YOLO | `lat_pre_<group>`，位于 `queue_after_mux` **输出之后** | `lat_yolo_C_<stage>_<group>`，位于第一阶段 `q_inf` 之后、converter 之前 | 每组 FIFO，`_pre_gN.csv`。能看到推理入口这段等待，测点在 TimeMux 和前一 queue 后面 |
| YOLO | 与 PRE 共用 `lat_yolo_C` | `lat_yolo_D_<group>`，在最后一个 `qtimetamux` 输出后、录像叠框之前 | 每组 FIFO，`_yolo_gN.csv`。涵盖两阶段的转换、推理、后处理及合并等候 |
| POST | 每组到达 `lat_yolo_D` 时覆盖该组最近时刻 | `lat_enc_mosaic` | 按组取最早／最新入口时刻，两份 `_post_earliest.csv`、`_post_latest.csv` |
| ENCODE | `lat_enc_in_mosaic`，位于 Mosaic capsfilter 后 | `lat_enc_mosaic`，在编码器后、H.264 parser 前 | 共享编码器 FIFO，`_encode.csv` |
| Mosaic E2E | 每路到达 `lat_dec` 时覆盖该路最近时刻 | `lat_enc_mosaic` | 按摄像头取最早／最新入口时刻，两份 `_e2e_earliest.csv`、`_e2e_latest.csv` |

`cN` 与 `gN` 是构建时的、从 0 开始的索引。复用方法时同时记录索引到相机／组 ID 的映射。共同出口位于本机编码器之后，时间范围截止到该探针，MKV 写入和客户端播放在其后。后级反压仍可能影响到达这些测点的耗时。

旧版串行 YOLO 每阶段把旁路视频和推理文本送入同一个 `qtimetamux`，该元素输出再进入下一阶段。历史配置为 `mode=sync`、`latency=2s`，这个值是等待配置，实际花费由逐帧探针测量。录像关闭后末级直接走 terminal queue/appsink，仍可测整段 YOLO。

```mermaid
flowchart LR
    T1["阶段一 tee"] --> I1["q_inf → C → converter → QNN → post"]
    T1 --> V1["q_byp：视频"]
    I1 --> X1["q_text：检测结果"]
    X1 --> M1["metamux 一"]
    V1 --> M1
    M1 --> T2["阶段二 tee"]
    T2 --> I2["q_inf → converter → QNN → post"]
    T2 --> V2["q_byp：视频"]
    I2 --> X2["q_text：检测结果"]
    X2 --> M2["metamux 二"]
    V2 --> M2
    M2 --> D["D：整段 YOLO 结束"]
```

## 3. 时钟、配对和 MosaicDual

探针读 `g_get_monotonic_time()`，GLib 返回微秒。旧实现乘以 1000 保存为纳秒，出入相减后再除以 1000 得到微秒。`GST_BUFFER_PTS` 表示媒体呈现时间。旧版用它过滤无效 buffer，并为通用 PTS 配对提供键。

### FIFO 和 PTS 配对

- **FIFO 是旧版 DECODE、PRE、YOLO、ENCODE 的实际模式。** 每个有效入口向队尾加入一个时刻，出口从队首取最早入口，无入口时跳过。实际回调在调用前检查 PTS 有效性。FIFO 的差值代表相同序号的入口与出口间隔，只有在一进一出、顺序一致时才可解释为同帧时延。
- **PTS 模式是旧计时器的默认接口。** 用有效 PTS 查询入口时刻，成功配对后删除记录，无效 PTS 或无匹配出口跳过。同一 PTS 再入会覆盖旧值，入口缓存到 4096 项时按插入顺序淘汰一半。上述主流程显式启用了 FIFO，另有两个 MosaicDual 计时器。若用 PTS 实现新的对应探针，先核对两端的 PTS 一致性、重复、重置和跨路碰撞。
- **异常先查配对覆盖。** 若入口出现 A、B、C，B 被丢，出口只有 A、C，FIFO 会把 C 的出口配给 B 的入口。解码重排、编码缓冲以及任何一端独立过滤无效 PTS，也会改变这种配对。诊断时增加入口数、出口数、无效 PTS 数和未匹配数。条件允许时使用稳定的帧标识验证首尾身份。

```mermaid
sequenceDiagram
    participant S as 入口探针
    participant Q as FIFO 时刻队列
    participant E as 出口探针
    S->>Q: A、B、C 依次入队
    E->>Q: A 出口弹出 A
    Note over S,E: B 在测量区间内丢失
    E->>Q: C 出口弹出 B
    Note over Q,E: 样本属于错配，需用帧标识或匹配覆盖发现
```

### MosaicDual 的两个估计

E2E 为每路相机保存最近一次解码出口时间。POST 为每个推理组保存最近一次末级 metamux 出口时间。两者都在编码出口取当前数组的快照，所有预期槽至少见过一次才开始计数。解码和分组入口继续刷新数组。旧代码并未从 Mosaic 输出 buffer 读取实际采用的 tile 清单。

```text
对 E2E 使用 T = 每路最近的解码出口时刻
对 POST 使用 T = 每组最近的末级 metamux 出口时刻

earliest = t_encode_out − min(T)
latest   = t_encode_out − max(T)
spread   = earliest − latest = max(T) − min(T)
```

对同一个编码出口，earliest 通常更大，容易被断流或低频支路的旧时间戳拉高。latest 可能由更新很快的某一路拉低。两个值描述已观测的最近到达时刻；如果 compositor 复用旧 tile，画面实际年龄需要该 tile 自己的输入帧标识和时刻。

```mermaid
flowchart LR
    CAM["每路最近解码时刻"] --> E["E2E 数组"]
    GRP["每组最近末级 metamux 时刻"] --> P["POST 数组"]
    CORE["编码出口的单调时钟"] --> G{"该数组的预期槽都见过数据？"}
    E --> G
    P --> G
    G -->|是| F["各算两条：出口减 min 与出口减 max"]
    G -->|否| MISS["该数组此次跳过，检查缺失槽与预期数"]
```

旧版 `latency_expected_cams` 的默认值为 16，而且正值覆盖计划相机数。因此，在单路试验里 E2E 可能始终没有有效样本，POST 仍可产生，因为它按实际组数等待。恢复测量时预期相机和组从本轮执行计划统计，并输出实际见过的槽。换拓扑、重启源或出现时间戳重置时，明确清理相应配对和缓存。

## 4. 历史跑法与复用条件

以下命令记录旧版实际入口，供恢复探针或使用带这些选项的历史构建时参考。当前 Pipeline 需要先恢复测点和报表后再启用这套跑法。

| 目标 | 当时运行选项 | 可得到的结果 |
|---|---|---|
| 带录制全段诊断 | `--record <file> --enable-latency --measure-yolo-inference --latency-csv <prefix>` | 六类区间，POST 和 E2E 各双口径 |
| 不录制的 YOLO 对照 | `--measure-yolo-inference --latency-csv <prefix>` | 每组整段 YOLO 的 FIFO CSV |
| 仅测录制相关区间 | `--record <file> --enable-latency --latency-csv <prefix>` | DECODE、PRE、POST、ENCODE、Mosaic E2E。独立 YOLO CSV 由另一开关控制 |

两个时延开关都配置 100 个 warmup。每个计时实例从**配对成功或 Mosaic 各槽已就绪的出口**开始计数，前 100 个有效出口不入 CSV。缺配对和未就绪事件不消费 warmup。每个相机、组或 Mosaic 指标的有效样本数可能不同。历史 CLI 对 `--enable-latency` 强制要求 `--record`，因为最后的共享测点在录制编码器输出。

```bash
# 在带旧探针的 Pipeline 根目录运行
# SNAPSHOT 为本次选择的快照，示例设为 16 路、每组 4 路的旧快照
SNAPSHOT=config_snapshots/demo_2stage_yolo_serial/pipeline.txt
out_dir="output/latency_run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out_dir"
./build/aibox_stream_pipeline_demo \
  --snapshot "$SNAPSHOT" --run-seconds 60 \
  --record "$out_dir/mosaic.mkv" \
  --tile-w 320 --tile-h 240 --mosaic-cols 4 \
  --enable-latency --measure-yolo-inference \
  --latency-csv "$out_dir/latency" \
  >"$out_dir/stdout.log" 2>"$out_dir/stderr.log"
```

旧 `test/run_group_latency.sh` 的默认分组是 2，默认快照名由 `pipeline_groupN.txt` 拼出。每组 4 路选 `pipeline.txt`，单路对照选 `pipeline_1cam.txt`，每组 1 路的 16 路试验选 `pipeline_group1.txt`。Mosaic 的 4 列是画面几何参数，与推理分组无关。旧矩阵使用 16 路 H.264、GLES、同一双阶段模型并保持 320×240 tile。改变分组时只换对应快照，保持源、处置策略、模型、录制开关和观测窗口一致。对照单路、16 路/4 组、16 路/8 组、16 路/16 组时，都记录时延和每路处理率。

旧另有两轮跑法：带录制 60 秒，冷却后不录制只测 YOLO 45 秒。它用于初步隔离录制影响。做定量 A/B 时应使用一致的稳态窗口、warmup 和指标，另记首次样本后的有效时间。由于旧逻辑在发送 EOS、等待 Pipeline 停止后统一汇总，建议未来用显式的稳态起止窗口区分停机排空样本。

```mermaid
flowchart TD
    P["固定模型、来源、分组变量和观测时长"] --> V["验源，核对插件和 FD／VPU 余量"]
    V --> R["带录像运行：开启六段探针"]
    R --> E["正常停止并核对输出文件、样本覆盖"]
    E --> O["对照运行：相同窗口，关闭录像，保留 YOLO 测点"]
    O --> S["按同一统计规则对比，并看每路进展和资源采样"]
```

旧脚本预检快照和 RTSP，用 `ulimit -n 8192` 缓解多组 FD 消耗，确认进程启动后按约每秒采样。资源 CSV 记录时间、uptime、进程 CPU、RSS、虚拟内存、可用的 GPU busy 和温度。CPU 用的是进程口径，多核时可超过 100%。保留实际缺测字段。记录运行配置、正常退出码、stdout/stderr、逐段 CSV、资源采样和录像文件。异常退出后先确认录制状态、进程和 VPU 会话再开下一轮。

## 5. CSV 和统计口径

命名前缀由 `--latency-csv` 指定。各段文件首行都是 `index,latency_us,latency_ms`。`index` 从 0 开始，表示该文件中 warmup 之后的样本顺序。**不同文件的 index 不能用来关联同一帧**。原 CSV 没有摄像头 ID、PTS 或跨段关联键。

- 旧 C++ 日志先排序，按 nearest-rank 计算 P50/P95/P99，取下标 `ceil(p × n) - 1`，其中 `p` 是比例。另输出 n、mean、min、max。
- 旧 Python 汇总读取 `latency_ms`，用 `p × (n - 1)` 在线性插值位置求分位。Decode 和 PRE 汇入所有相机／组的样本，YOLO 同时输出每组和合并结果。合并结果的权重来自实际样本数。对比报告先统一分位数算法，并保留组数、各组 n 及缺测情况。
- 旧汇总的 **E2E 甲 = Decode P50 + YOLO P50 + POST latest P50**。**甲 + PRE** 再加 PRE P50。ENCODE 单独用于诊断，POST 的终点已经在编码后。旧表里的甲是对照估算值，各段样本来自不同统计总体，分位数相加也不能给出某个真实帧的 E2E 分位数。Mosaic 的 earliest/latest 用来检查整体走势，结果单列。

下面的 Python 示例可直接保存为 `summarize_latency.py`。输入是一个旧格式 CSV 目录，可选第二个参数指定文件名前缀，默认 `latency`。各段缺测显示 `NO DATA`。

```python
import csv
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
prefix = sys.argv[2] if len(sys.argv) > 2 else "latency"

def values(pattern):
    samples = []
    for path in sorted(root.glob(f"{prefix}_{pattern}.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                value = float(row["latency_ms"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{path}: invalid latency {value}")
                samples.append(value)
    return sorted(samples)

def summarize(label, samples):
    if not samples:
        print(f"{label}: NO DATA")
        return None
    quantiles = []
    for p in (0.50, 0.95, 0.99):
        index = p * (len(samples) - 1)
        lower = int(index)
        upper = min(lower + 1, len(samples) - 1)
        quantiles.append(samples[lower] + (samples[upper] - samples[lower]) * (index - lower))
    p50, p95, p99 = quantiles
    print(f"{label}: n={len(samples)} p50/p95/p99={p50:.2f}/{p95:.2f}/{p99:.2f} ms "
          f"mean={statistics.mean(samples):.2f} max={samples[-1]:.2f} ms")
    return p50

for path in sorted(root.glob(f"{prefix}_yolo_g*.csv")):
    group = path.stem[len(prefix) + 1:]
    summarize(group, values(group))

segments = ("dec_c*", "pre_g*", "yolo_g*", "post_latest",
            "post_earliest", "encode", "e2e_earliest", "e2e_latest")
p50 = {name: summarize(name, values(name)) for name in segments}
parts = tuple(p50[name] for name in ("dec_c*", "yolo_g*", "post_latest"))
if all(value is not None for value in parts):
    estimate = sum(parts)
    print(f"E2E_甲 P50 estimate: {estimate:.2f} ms")
    if p50["pre_g*"] is not None:
        print(f"E2E_甲+PRE P50 estimate: {estimate + p50['pre_g*']:.2f} ms")
else:
    print("E2E_甲: incomplete")
```

## 6. 用录制 PTS 交叉排查，避免误读时延

历史辅助脚本对同一段 MKV 同时看 aggregator 进展、文件大小、容器视频属性、解码帧数、首尾及去重后的 frame PTS。录制卡顿时可把首尾时间、重复或跳跃与推理进展一并对照。下面保留可按当前文件复用的命令。

```bash
gst-discoverer-1.0 "$mkv"
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=nb_read_frames,avg_frame_rate,r_frame_rate,duration \
  -of default=noprint_wrappers=1 "$mkv"
ffprobe -v error -select_streams v:0 -show_entries frame=pts_time,pkt_dts_time,pict_type \
  -of csv=p=0 "$mkv"
```

PTS 用于判断媒体时间线是否推进。对照容器报告、实际读取帧数、首尾 PTS、独立 PTS 数和播放情况。它提供帧率和停顿证据，单独无法得到从摄像头曝光到屏幕呈现的墙钟耗时。

| 现象 | 优先核对 |
|---|---|
| PRE 高而单元素不慢 | 确认测点覆盖 `q_inf`，用队列积压、各组实际处理率和上游进帧率交叉验证。结合丢帧和 FIFO 匹配覆盖解释 |
| ENCODE 数秒但 POST latest 只有几毫秒 | POST 用最近组时刻，可能被更新的帧刷新。分别核对编码入口／出口计数、PTS 重排、录制反压；将编码器内部执行与路径滞留分开 |
| Mosaic E2E 为空 | 先核对预期槽与实际相机数，再查每槽是否收到数据以及结束时是否清完 100 个 warmup |
| earliest 偶发很高 | 看最旧槽的最后进展、RTSP 是否间歇，以及 compositor 是否复用画面。并列报告 latest 和各路间隔 |
| 分组变小而 YOLO 变慢 | 只把测试结论用于该轮拓扑。保持模型、板端环境和源一致，再用每组日志和热点 profile 验证多链竞争 |

## 7. 在现版恢复测量时的边界

现版的单元素摘要保留作局部读数。若需要复现旧区间，分别接入需要的分段 probe，使用 `camera_id + frame_id` 等实际验证可传播的标识。可能跨重连或合流时同时检查 epoch 和组身份。对 decoder 或 encoder 等身份可能消失的位置，先做 PTS 和两侧计数对照，再选 PTS 或 FIFO。将测点、观测窗、有效键、配对率、丢弃原因一起落盘。探针尽量只记录元数据和时刻，避免为计时映射或复制视频 payload。

若要得到真正的同帧或每 tile 端到端时延，需要先证明输出仍能可靠找到它实际消费的输入。合成、编码与播放的端点按本次实验目的明确限定，跨主机测量还需单独核实时钟或采用可见标记闭环。旧 MosaicDual 可继续作为辅助，但与这种同帧测量分开命名。

历史依据包括旧 `LatencyMeasurer`、`GstPipelineBuilder`、`main.cpp`、`run_group_latency.sh`、`parse_group_latency.py` 和录像 PTS 辅助脚本。用备份中的两组 CSV 交叉复算了原版分段汇总。本文记录了方法和可复用的最小统计示例，未运行当年的板端拓扑。
