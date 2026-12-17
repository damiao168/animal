# Animals-10：只用 CPU 的动物图像分类

按原始划分在验证集选出 DINOv2-S/14 全局特征模型，测试集答对 **2,588 / 2,618 张（98.85%）**，比 MobileNetV3-Small 基线净多判对 **187 张**，提高 **7.14 个百分点**。十类宏平均 F1 为 **0.9877**。

[实验报告 PDF](report/第__组+基于迁移学习的动物图像分类.pdf) · [可编辑报告 HTML](report/第__组+基于迁移学习的动物图像分类.html) · [课堂汇报 PPTX](slides/第__组+基于迁移学习的动物图像分类.pptx) · [代码和讲解提纲](code/讲解提纲.md)

封面及文件名的组号留空。请下载后在本地填写组号、行政班级、学号、姓名和分工，不要把个人信息上传到公开仓库。报告 HTML 可离线打开，直接在封面表格中填写，按 Ctrl+P 选择 A4、无边距、开启背景图形、关闭页眉页脚，检查预览后另存为 PDF。PPT 可直接编辑表格单元格，讲解提示在备注区。

## 同一划分、五次训练

| 方案 | 特征 | 最佳轮次 | 验证集正确数（准确率） | 测试集正确数（准确率） |
|---|---|---:|---:|---:|
| 基线 | MobileNetV3-Small | 20 | 2,396（91.52%） | 2,401（91.71%） |
| **优化 1，选用** | DINOv2 全局标记 CLS | 13 | **2,596（99.16%）** | **2,588（98.85%）** |
| 优化 2 | CLS + 图块特征均值 | 5 | 2,595（99.12%） | 2,592（99.01%） |
| 优化 3 | 在优化 2 上加入卷积特征 | 13 | 2,593（99.05%） | 2,590（98.93%） |
| 复核后重训 | 仅调整优化 1 的训练数据 | 3 | 2,595（99.12%） | 2,589（98.89%） |

每组只用验证集选轮次，准确率相同时取交叉熵更低者。先[锁定方案](results/selection.json)，再用同一批测试图评估全部模型。优化 2 的测试准确率最高，但不据此重新选型。主方案纠正基线的 197 个错误，也新增 10 个错误。30 张误判中，蝴蝶与蜘蛛互相错分 7 张；羊的召回率最低，177 / 182（97.25%）。

[测试指标与配对比较](results/test.json) · [逐图预测](results/predictions.csv) · [混淆矩阵](results/confusion.png) · [正误样例](results/examples.jpg) · [各轮训练日志和分类头](results/)

## 训练标签复核

对 20,943 张训练图做五折交叉预测，逐图核对 [184 张分歧样本](results/review_candidates.csv)。按图像证据更正 31 张，排除 48 张不属于十类等不适用样本，其余 105 张沿用原标。例：`cow/cow_0505.jpeg` 是一群鸡。多目标图不因模型置信度高而直接改标。所有变动仅在[路径级修正清单](corrections.csv)中记录，原图和三份工作簿未变。

同配置在 20,895 张训练图上重训，验证集少判对 1 张；测试集改对 4 张、新错 3 张，净增 1 张（配对精确检验 p = 1.00）。这不能说明改标稳定提分。基线到优化 1 还同时改变了预训练方式、骨干结构和输入尺寸，不能把总收益归因于单一因素。

## 复现实验

在仓库根目录操作。推荐 Python 3.12、x86-64 Linux 或 Windows，配合 Git LFS。课程图片在原始压缩包内，程序直接读取，无需解压。不要使用只有约 134 字节的 LFS 指针代替实图。

```bash
git lfs install
git lfs pull
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python code/dataset.py
python code/test_guards.py
```

安装的是 PyTorch CPU 轮子。首次运行会下载 [MobileNetV3-Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) 和 [DINOv2-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) 的公开预训练权重。脚本将模型和张量留在 CPU 上，不需要 CUDA。DINOv2 使用 CPU BF16 自动混合精度，部分旧 CPU 上较慢。不同 CPU 或库版本可能造成少量数值差异。

**只复测已保存的分类头**：完成安装和数据检查后，直接执行 `python code/test.py`。所有模型均以固定权重推理，不再选优。每个 .pt 文件只含本实验训练的分类头、使用的特征配置和最佳轮次统计，不重复上传官方骨干。

**从头复现对照和复核**：

```bash
python code/train.py all
python code/audit.py
python code/clean.py
python code/test.py
```

1. `dataset.py` 校验压缩包 SHA-256、三份来源表及图像路径，扫描内容完全相同的副本。输入在 EXIF 方向修正后转 RGB，按指定尺寸双三次缩放并归一化。
2. `model.py` 计算固定的全图特征，缓存在本地 `.features/`。若更换图片、划分顺序、模型或预处理，请先清空该缓存。模型不读取文件名或目录名作为输入。
3. `train.py all` 依次运行基线、全局标记、加入图块均值、融合卷积特征。可用 baseline / cls / pooled / fusion 单独运行。训练全程使用种子 2026、20 轮、AdamW、批量 256 和交叉熵。
4. `audit.py` 在训练集做分层五折样本外预测，输出候选清单及本地 `review_pages/`。**不会自动改标**。重现本次处理时直接用已有 corrections.csv。复核新数据时应看图后逐条写入，原图所属类别和最终处理须分开。
5. `clean.py` 只允许覆盖训练路径，遇到重复路径、无证据或原标冲突会停止。原标签最优方案按相同超参数重训，输出验证选型记录。
6. `test.py` 加载锁定的分类头，记录预测、混淆矩阵、各类指标、Wilson 置信区间与配对正确数变化。

仅修正训练标签，不改动原图、原始工作簿、验证和测试真值。原始测试标签本身可能含噪，结果只代表给定划分。预训练语料是否与本数据集重合未经验证。
