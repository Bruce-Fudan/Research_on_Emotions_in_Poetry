# Poetry Sentiment Submission / 诗歌情感研究提交包

A public, self-contained package for Chinese poetry sentiment analysis: cleaned corpora, final ensemble model, annotation rules, raw statistics, and 12 figures.
本目录是面向中文诗歌情感分析的公开提交包：包含清洗后语料、最终集成模型、标注与分类规则、统计原始数据和 12 张图表。

## Repository Structure / 目录结构

```text
submission/
├── README.md                         # 本文件（中英双语）
├── REPORT.md                         # 我们做了什么，得到什么
├── LICENSE                           # Hippocratic License 3.0 (cl-law-mil-sv)
├── NOTICE.md                         # 第三方版权/上游模型许可说明
├── model/                            # Final model (T1.3 ensemble)
│   ├── base_model/                   # hfl/chinese-roberta-wwm-ext local files
│   ├── checkpoints/
│   │   ├── base_wce.pt               # ensemble member A (weighted CE)
│   │   └── base_s123.pt              # ensemble member B (seed=123)
│   └── ensemble_config.json          # ensemble / fusion / threshold config
├── corpus/                           # Cleaned corpora and annotation data
│   ├── chinese_modern_poetry/        # 4584 md files (4581 unique poems)
│   ├── world_poetry_translation/     # 5074 cleaned texts (4893 effective poems)
│   └── annotations/                  # corrected labels, active learning, pseudo labels, manifests
├── docs/
│   ├── TRAINING.md                   # public training notes
│   ├── CLASSIFICATION_RULES.md       # annotation rules & inference rules
│   └── TOP40_POETS.md                # Top 40 Chinese + Top 40 foreign poets
├── stats/                            # raw statistics (no plots)
│   ├── stats_overall.csv
│   ├── stats_by_poet.csv
│   ├── stats_chinese_by_era.csv
│   ├── stats_chinese_by_school.csv
│   ├── stats_foreign_by_country.csv
│   ├── top40_poets_manifest.csv
│   ├── remaining_stats_summary.json
│   └── predictions/                  # per-poem predictions (all / non-train / unlabeled)
├── figures/                          # 12 PNG figures, 300 DPI (Chinese labels)
└── scripts/
    └── make_figures.py               # reproducible plotting script
```

## What Is Inside / 内容说明

- **Corpus / 语料**：中文现代诗 4584 个文件（去重 4581 首）；外国诗中译 5074 篇清晰文本（建模有效口径 4893 首：poem 类型、去重、排除 >3000 字符长作品与 paratext）。有效合计 9474 首。详见 `REPORT.md` 与 `docs/TRAINING.md`。
- **Labels / 标签**：0~1 连续情感分（步长 0.1，0.5 中性），同时映射为三分类（neg/neu/pos）与对称五级（-2~+2）；标注为 AI silver label，规则见 `docs/CLASSIFICATION_RULES.md`。
- **Model / 模型**：最优模型为 `base_wce + base_s123` 集成（`hfl/chinese-roberta-wwm-ext` 底座，`alpha=0.15`，阈值 `neg≤0.32 / pos≥0.60`）。测试集 496 首：MAE 0.0952、Spearman 0.739、QWK 0.740、±0.2 内 88.3%、五级头 MacroF1 0.524、三分类 MacroF1 0.664。
- **Statistics / 统计**：全库 9474 条预测分布（整体/诗人/中国年代/中国流派/外国国家）、非训练集合 4908 条及完全未标注 4067 条口径；12 张图的数据与 `stats/` 一致，图均为全库口径。
- **Figures / 图表**：`fig01`–`fig12`，包括整体分布、分数密度、中外 Top 40 诗人分布与均值排名、中国年代/流派、国家分布与排名、全部合格诗人（n≥20，共 94 位）均值排名；小样本 n<10 标 `△`。

## Data Notes / 数据说明

- 中文现代诗：4584 个 `.md` 文件（3 首正文重复，去重后 4581 首）。
- 外国诗中译：5074 个清洗文本（14 篇 paratext、部分长作品与重复文本）；建模有效口径为 4893 首。
- 建模有效合计 9474 首；用于训练 4566 条（原训练 2475 + 主动学习 400 + 伪标签 1691），未用于训练 4908 条，完全未标注 4067 条。
- 标签为 AI silver label，已进行盲标一致性检查（150 条重测 ±0.1 内 89.3%；300 条标签复核 ±0.1 内 92.0%；200 条测试抽检 ±0.1 内 93.5%），但尚无全面真人金标准。
- 预测分数适合排序与聚合分析；逐首精确判定请结合置信度与人工复核。
- 许可：项目原创代码/文档/标注/统计/图表按 `LICENSE`（Hippocratic License 3.0 cl-law-mil-sv）发布；语料、译本与上游底座模型版权归属见 `NOTICE.md`，不适用本项目许可。

## Acknowledgements & Principles / 致谢与使用原则

- **致谢**：感谢 shiku.org 的语料来源、HFL 开源的 `hfl/chinese-roberta-wwm-ext` 底座模型、所有诗人与译者，以及 PyTorch / Transformers / scikit-learn / matplotlib 等开源工具；详细第三方声明见 `NOTICE.md`。
- **开放**：希望本项目及其衍生物保持开放、可获取，服务于诗歌研究、人文计算与教育等非商业研究目的。
- **不作恶 / Do No Harm**：不希望本项目被用于公民监视/大规模监控、军事活动、执法用途，或任何容易造成伤害的领域；与 `LICENSE`（Hippocratic License 3.0, cl-law-mil-sv）的伦理条款一致。

## Reproduce / 复现

```bash
cd submission
python3 scripts/make_figures.py   # regenerate the 12 figures into figures/
```

Details see `REPORT.md`, `docs/TRAINING.md`, `docs/CLASSIFICATION_RULES.md`.
