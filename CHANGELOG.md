# Releases · 版本记录

## Unreleased · Dense attention staging

- Optional plan preparation and tile reuse for full attention, with device byte checks and offline latency reports. The standard sampler remains the default. See [measurement scope](lab/dense_attention.md).
- 新增可选的提前构建与临时块复用。仅通过 CPU 测试，目标 GPU 整片耗时与画质尚待对照。

## Unreleased · Elastic cache

- Add opt-in segmented cache growth and overlap local reads with GPU cache retrieval in hybrid mode. Keep the previous sampler as default. See [offline tests and monitoring](lab/elastic_cache.md).
- 新增分段扩容、缓存和磁盘并行回读、逐层命中核验。仅限独立验证，未修改生产默认配置。

## Unreleased · Paired prefetch

- Add an opt-in two-slot prefetch schedule, retain checked bytes across cache growth, and include offline replay and output parity tools. The historical timing traces are estimates only for the new layout.
- 新增可选的双缓冲排程、扩容缓存复用和音画校验工具。新布局仅做离线验证。

## Unreleased · Audio and cold start

- Add a separate eight-step scene runner, EAR stereo decoding, lossless video remux checks and CUDA attention timing.
- Add opt-in direct expert placement and offline tests. Historical measurements and videos are unchanged. No direct-start GPU speedup is claimed.
- 新增独立有声入口与冷启动直载选项。原始对比数据不变。

## v1.2.0 · English benchmark edition / 英文版

- Rebuilt 59 English chapters from 206 distinct source variants. Preserved the Chinese edition, original prompts and measurements.
- Added a 10-second preview, bilingual playback with shared timecodes, translated setup and validation notes, and English CSV exports.
- 新增英文版 59 章对比片、双语选章播放器、英文复现文档和计时表。原版保留在[中文首页](README.zh-CN.md)。

## v1.1.0 · 远景修正

- 发布 V40 两档处理、三栏对照和逐帧校验方法。原来的 206 版本合集保留原样。
- 补充混合精度注意力的预检脚本及说明。V41 的生成端试验配方单独提供，效果待验证。

## 逐蝶 · 完整对比片

- 补充 59 章完整视频、仓库首页动态预览和在线选章播放器，标明 RTX PRO 6000 96 GB 单卡实验环境。原版发布标签保留，视频作为追加附件提供。

## v1.0.0 · 逐蝶

- 发布 R16 合步实验的权重及结构说明，固定社区 DMD2 V3 / V4 上游来源、版本与校验值。
- 整理双参考图、提示词、九轮采样参数、逐条计时、失败记录、后期参数与远近景对比。
- 发布版改用单次本地入口、本地分片映射和可选网络读取。移除云端调度、身份配置、任务守护及私有目录依赖。训练激活缓存未随附。
- 核验离线文件、四套计划和样片复现。尚未在新 GPU 上验证整理后的完整单卡执行入口。

新实验继续在本仓库更新。记录输入、步数、计时口径和失败条件，区分当次计算与复用成本。仅提交可公开的素材，较大样片按版本放在 Releases。
