# 持续负载与资源采样

用户需要持续负载、CPU 或内存时，用独立运行记录采样。先得到常规时延，再视需要安排足够长的同配置推理，以取得有效采样窗口。记录采样工具、间隔、空闲基线时长、运行取样范围、功耗档、温度或频率（有数据时）、并发负载和有效样本数。

## 采集数据

- 空闲和运行阶段以相同间隔读取 `/proc/stat` 的汇总 CPU 行。用相邻读数的增量计算整机 CPU 忙时间占比。累计值避免重复加 guest 字段，并记录是否把 iowait 算入空闲。
- 运行阶段采样实际 `qnn-net-run` PID 的 `/proc/<pid>/stat`，通过 utime/stime 增量和系统时钟频率换算进程 CPU。以一个逻辑核为 100%，多核进程可以超过 100%。用 `/proc/<pid>/status` 的 `VmRSS`，或把 stat 的 RSS 页数按系统页大小转换成 KiB。进程退出后停止采样。
- GPU 或 devfreq 只读取实际存在的节点。记录设备归属、路径、计数器单位，使用增量而非累计忙时间计算占用。计数增量不可用时以空值表示。可用频率单独保留。NPU/HTP 占用率需要目标板实际提供的计数器。
- 同时保存原始 profile、推理完成数和推理日志。采样时跳过的记录与推理 warmup 分别记录。对比时写清资源采集是否与测速同时运行。

## 离线汇总

向 [资源统计脚本](../scripts/summarize_resources.py) 提供以下 CSV 列。额外列可保留：

- 空闲 CSV 包含 `timestamp,total_cpu_percent`。
- 运行 CSV 包含 `timestamp,proc_cpu_percent,proc_rss_kb,total_cpu_percent`，其中 `proc_rss_kb` 为 KiB。
- 可选 sysfs CSV 包含 `timestamp,node,type,util_percent,cur_freq,raw_path`。每条路径独立汇总，频率保留采集端单位。空、NA、N/A 视为缺测。

先按 Skill 入口设置 `SKILL_DIR`，在本次采样 CSV 所在的工作目录运行。 [脚本路径](../SKILL.md#脚本路径)

```bash
python3 "$SKILL_DIR/scripts/summarize_resources.py" --baseline baseline_cpu_usage.csv \
  --process proc_cpu_usage.csv --sysfs sysfs_resource.csv \
  --interval 0.2 --running-skip 50 --out resources.json
```

脚本对每项指标单独计数，`--running-skip` 跳过运行阶段开头的有效资源样本。采样间隔和跳过的样本数按实际采集配置填写。记录空闲和运行阶段的整机 CPU、单核口径的进程 CPU 及 RSS。缺测的设备利用率保留空值。
