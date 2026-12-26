# 板端内存压力排查

[2026-11-30 多路清理与 SigLIP2 对照](20261130_eviction/REPORT.md) · [采样与归因方法](../../docs/engineering-notes/03_siglip_worker_webrtc_debug.md#media-memory)

在 Pipeline 项目根用 Python 3 标准库离线复算，无需板卡、运行服务或历史工作目录。

```sh
python -I -B tests/memory_pressure/20261130_eviction/verify.py
```

[复算脚本](20261130_eviction/verify.py) 读取同目录 `fixtures/` 的两张表。它检查指定时点的 CNN 与 Scene 进程数量、PSS 中位数、两次标注流切页及内存低点，输出各窗口首尾差。缺样、重复 PID 或关键结果不符时返回非零。通过代表历史摘录可复算，不能据此判定当前固件已解决 OOM。
