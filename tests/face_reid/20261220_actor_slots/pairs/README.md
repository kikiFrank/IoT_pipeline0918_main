# 单机位互补模板回放

在 2026-12-20 的两人回放集上，历史长度为 3 时，现有多模板正确沿用 32/32，人工选一正一背 31/32，动态选一对 29/32。三组均未串号。动态方案漏掉的三次均为第 7 路背影查询。因此保留多模板为默认方案。详见 [results.csv](results.csv)。

## 复现

在 Pipeline 工程根目录执行。把 `FEATURES_TSV` 设为上轮 `bodycheck/features.tsv` 的路径。仓库不包含人体图片或向量。

```sh
base=tests/face_reid/20261220_actor_slots/pairs
g++ -std=c++17 -O2 -Wall -Wextra -I include src/reid/BodyIdentityManager.cpp "$base/replay.cpp" -o /tmp/reid_pair_replay
/tmp/reid_pair_replay "$FEATURES_TSV"
```

输入共 65 行，每行是 `CC_SSS_P_V.raw`、制表符和 512 个空格分隔的 OSNet 特征值。CC 是两位通道号，SSS 是三位原片秒数，P 是匿名行人标记 b 或 w，V 为 F 正面、B 背面、S 侧面。侧面不参与此次检索。

## 方法

依次采用第 4、6、8、9 路中的一路作为唯一来源，每次新建独立图库，按两位行人各自的轨迹建号。每人的质量分固定 0.90，原有学习下界 0.66，检索下界 0.70，领先量 0.02。各方案来自相同原始样本。

- `multi` 以两张正面起步，按时间学习剩余正面、背面。
- `manual_pair` 借助手工朝向标签直接写入第一张正面与第一张背面，不再学习。它用到了在线决策无法预知的信息。
- `dynamic_pair` 与 multi 的唯一差异是将 `BodyIdentityPolicy::camera_pairs` 设为 true，每个身份每机位保留质量最高样本及合格且外观差异最大的第二份。等质量时保留先到者。

对第 4、6、7、8、9 路中除来源外的四路，各用两人背影序列末端的 `Evidence(2, 0.75)` 查询，共 32 次。CSV 的 stored 为四次建库后模板数之和。missed 中 `4>7w` 代表从第 4 路建库，未能沿用第 7 路 w 的号码。

样本由人工框选，且不同来源复用了相同查询，结果仅比较人体模板和短期历史策略，不能推算全片准确率。此次未运行检测、跟踪、演员槽位和人脸裁决。
