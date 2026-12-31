# NOTICE / 版权与第三方声明

## 1. Project License / 本项目许可
Original code, documentation, annotation labels, statistical tables, and figures in this repository are released under the **Hippocratic License 3.0 (cl-law-mil-sv)**, see `LICENSE`.

Copyright (c) 2026 **Bruce-Fudan**  
Webpage: https://bruce-fudan.github.io  
Email: bruce-fudan@outlook.com

## 2. Third-Party Content / 第三方内容（不适用本项目 LICENSE）
- **Chinese modern poetry corpus** (`corpus/chinese_modern_poetry/`): cleaned from the public source shiku.org (中国现代诗歌大全). Copyright and moral rights remain with the original poets/rights holders; included for non-commercial research and educational use only. This project does not claim ownership or relicense these texts.
- **World poetry in Chinese translation** (`corpus/world_poetry_translation/`): cleaned from shiku.org (国际诗库·外国诗歌). Copyright in original poems and Chinese translations remains with the respective authors, translators, and rights holders; included for research/educational purposes only. If you are a rights holder and want content removed, please open an issue.
- **Base model** `hfl/chinese-roberta-wwm-ext` (`model/base_model/`): © Harbin Institute of Technology & iFLYTEK Research (HFL), licensed under **Apache License 2.0** (https://huggingface.co/hfl/chinese-roberta-wwm-ext). The Apache-2.0 license and attribution apply to the base model; the Hippocratic License applies only to the project's original contributions and does not replace upstream licenses.
- Fine-tuned checkpoints in `model/checkpoints/` are derived from the Apache-2.0 base model; retain the upstream attribution and license notice when redistributing.
- Analysis libraries (PyTorch, Transformers, scikit-learn, SciPy, NumPy, matplotlib) are not bundled; their own licenses apply.

## 3. Data Use Caveat / 数据使用提示
Sentiment labels are AI-produced silver labels, not human ground truth. Predictions and aggregate statistics are for research/exploratory use; they are not suitable as definitive judgments on individual works or individuals.


## 4. Acknowledgements & Principles / 致谢与项目原则
### 致谢
感谢 shiku.org（中国现代诗歌大全 / 国际诗库·外国诗歌）提供的公开语料来源，感谢 HFL（哈尔滨工业大学与科大讯飞联合实验室）开源的 `hfl/chinese-roberta-wwm-ext` 模型，感谢所有诗人与译者，以及 PyTorch、Transformers、scikit-learn、NumPy、SciPy、matplotlib 等开源工具的作者与维护者。本项目的标注、训练、统计与图表工作由 Bruce-Fudan 完成；标注过程中使用了 AI 辅助，详见 `docs/TRAINING.md` 与 `REPORT.md`。

### 项目原则
1. **保持开放**：希望本项目及其衍生物保持开放、可获取，服务于诗歌研究、人文计算与教育等非商业研究目的；欢迎在遵守本项目许可证与第三方版权声明的前提下复用与改进。
2. **不作恶 / Do No Harm**：本项目不希望被用于公民监视/大规模监控、军事活动、执法用途，或任何容易对个人、群体与社会造成伤害的领域。此原则与 `LICENSE` 中 Hippocratic License 3.0 的伦理条款一致。
3. **尊重来源与权利**：语料、译本与底座模型的版权归原作者、译者、来源站及上游模型方所有；本项目不主张对其拥有权利，详见本文件第 2 节。
