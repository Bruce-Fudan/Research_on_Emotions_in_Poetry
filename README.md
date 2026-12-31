# Research on Emotions in Poetry / 诗歌情感研究

A research project on sentiment in Chinese poetry, covering Chinese modern poetry and Chinese translations of world poetry.
一个面向中文诗歌的情感分析研究项目，语料覆盖中国现代诗与外国诗中译。

## Overview / 项目简介

- **Corpus / 语料**：9474 effective poems — 4581 unique Chinese modern poems and 4893 Chinese-translated foreign poems.
- **Task / 任务**：predict a continuous sentiment score in `[0, 1]` (step 0.1, 0.5 = neutral), with derived 3-class and symmetric 5-level labels.
- **Model / 模型**：ensemble of two fine-tuned `hfl/chinese-roberta-wwm-ext` models (`base_wce` + `base_s123`, `alpha=0.15`), with a regression head and a 5-level classification head.
- **Results / 结果**：on a held-out test set of 496 poems — MAE **0.0952**, Spearman **0.739**, QWK **0.740**, ±0.2 hit rate **88.3%**, 5-level head Macro-F1 **0.524**, 3-class Macro-F1 **0.664**.
- **Outputs / 产出**：clean corpora, annotation data, model weights, raw statistics, and 12 figures.

## Repository Structure / 仓库结构

```text
.
├── README.md                     # This file / 本文件
├── REPORT.md                     # What we did & what we got / 研究总结
├── LICENSE                       # Hippocratic License 3.0 (cl-law-mil-sv)
├── NOTICE.md                     # Third-party notices & project principles / 第三方声明与原则
├── model/
│   ├── base_model/               # hfl/chinese-roberta-wwm-ext local files
│   ├── checkpoints/
│   │   ├── base_wce.pt           # ensemble member A (weighted CE)
│   │   └── base_s123.pt          # ensemble member B (seed=123)
│   └── ensemble_config.json      # ensemble weights, thresholds, metrics
├── corpus/
│   ├── chinese_modern_poetry/    # 4584 md files (4581 unique poems) + _manifest.csv
│   ├── world_poetry_translation/ # 5074 cleaned texts (4893 effective poems) + _manifest.csv
│   └── annotations/              # corrected labels, active-learning and pseudo-label data
├── docs/
│   ├── TRAINING.md               # Training pipeline and evaluation summary
│   ├── CLASSIFICATION_RULES.md   # Annotation rubric & inference rules
│   └── TOP40_POETS.md            # Selected top 40 Chinese and foreign poets
├── stats/
│   ├── stats_overall.csv
│   ├── stats_by_poet.csv
│   ├── stats_chinese_by_era.csv
│   ├── stats_chinese_by_school.csv
│   ├── stats_foreign_by_country.csv
│   ├── top40_poets_manifest.csv
│   ├── remaining_stats_summary.json
│   └── predictions/              # per-poem predictions (all / non-train / unlabeled)
├── figures/                      # 12 PNG figures (300 DPI, Chinese labels)
└── scripts/
    └── make_figures.py           # reproduces all figures
```

## Data & Labels / 数据与标签

- **Chinese modern poetry / 中文现代诗**：4584 `.md` files, 4581 unique poems (3 duplicate bodies), 519 poets.
- **World poetry in Chinese translation / 外国诗中译**：5074 cleaned texts; effective modelling set 4893 poems (poem type, deduplicated, >3000-character long works and paratext excluded), 94 countries/regions.
- **Annotation data / 标注数据**：
  - 3316 main annotations: train 2475 / val 345 / test 496 (split by poet/country groups).
  - 400 active-learning annotations and 1691 high-confidence pseudo-labelled samples.
  - 300 label-noise review samples and 200 test spot-check samples.
- **Label scheme / 标签体系**：
  - Continuous score `0.0–1.0` in steps of `0.1` (`0` strongly negative, `0.5` neutral, `1` strongly positive).
  - 3-class: negative / neutral / positive.
  - 5-level: `-2` (0.0–0.2), `-1` (0.3–0.4), `0` (0.5), `+1` (0.6–0.7), `+2` (0.8–1.0).
- Labels are AI-produced silver labels with multiple consistency checks; details, annotation rules, and caveats are in `docs/CLASSIFICATION_RULES.md` and `docs/TRAINING.md`.

## Model / 模型

The final model is an ensemble of two fine-tuned `hfl/chinese-roberta-wwm-ext` checkpoints:

1. each member outputs a regression score and 5-class probabilities;
2. ensemble score = `0.15 × mean(regression scores) + 0.85 × (mean 5-class probabilities · class conditional means)`;
3. 3-class thresholds: `neg ≤ 0.32`, `pos ≥ 0.60`; 5-level labels follow the score mapping above.

Full settings and evaluation tables: `docs/TRAINING.md`, `model/ensemble_config.json`.

## Figures / 图表

All figures use the full 9474-poem corpus, Chinese labels, 300 DPI, white background, and a muted blue→ivory→terracotta palette:

| Figure | Content |
|---|---|
| `fig01_overall_sentiment_distribution.png` | Overall sentiment distribution (all / Chinese / foreign) |
| `fig02_score_density.png` | Continuous score density: Chinese vs foreign |
| `fig03_chinese_top40_poets.png` | Sentiment profiles of top 40 Chinese poets |
| `fig04_foreign_top40_poets.png` | Sentiment profiles of top 40 foreign poets |
| `fig05_chinese_era_distribution.png` | Sentiment distribution by Chinese era |
| `fig06_chinese_era_mean_trend.png` | Mean sentiment trend by era (95% CI) |
| `fig07_chinese_school_profile.png` | Sentiment profiles by Chinese poetry school (n≥20) |
| `fig08_world_country_profile.png` | Sentiment profiles by country/region (n≥20) |
| `fig09_world_country_mean_ranking.png` | Country/region mean sentiment ranking (95% CI) |
| `fig10_all_poets_mean_ranking.png` | All qualifying poets (n≥20, 94 poets) mean ranking |
| `fig11_chinese_top40_poets_mean_ranking.png` | Top 40 Chinese poets mean ranking (95% CI) |
| `fig12_foreign_top40_poets_mean_ranking.png` | Top 40 foreign poets mean ranking (95% CI) |

Small samples (`n<10`) are marked with `△` in figures; point charts include 95% bootstrap confidence intervals.

## Acknowledgement & Principles / 致谢与原则

- Thanks to shiku.org for the public poetry sources, HFL for the open base model, all poets and translators, and the maintainers of PyTorch, Transformers, scikit-learn, NumPy, SciPy, and matplotlib.
- We hope this project and its derivatives remain open and accessible for poetry research, digital humanities, and education.
- **Do No Harm / 不作恶**：we do not wish this project to be used for citizen/mass surveillance, military activities, law enforcement, or other harmful applications. This aligns with the ethical terms of the Hippocratic License 3.0.
- Third-party content and upstream model licenses are described in `NOTICE.md`; they are not relicensed by this project.

## License / 许可

Original code, documentation, annotation labels, statistics, and figures are released under the **Hippocratic License 3.0 (cl-law-mil-sv)**. See `LICENSE` and `NOTICE.md` for details and third-party attribution.

## Citation / 引用

If you use this repository, please cite it as:

```text
Bruce-Fudan. Research on Emotions in Poetry.
https://github.com/Bruce-Fudan/Research_on_Emotions_in_Poetry
https://bruce-fudan.github.io
```
