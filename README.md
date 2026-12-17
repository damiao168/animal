# Animals-10：只用 CPU 的动物图像分类

用复核后的 **20,895 张训练图**从头训练四个分类头。验证集选定 DINOv2-S/14 全局特征与图块均值拼接。它在原始测试集上判对 **2,590 / 2,618 张（98.93%）**，宏平均 F1 为 0.9882。比同批数据训练的 MobileNetV3 基线多判对 193 张，提高 **7.37 个百分点**。四模型硬投票的测试准确率达到 **99.12%**，但验证集比主模型少判对 2 张，不按测试成绩重新选型。

[实验报告 PDF](report/第__组+基于迁移学习的动物图像分类.pdf) · [可编辑报告 HTML](report/第__组+基于迁移学习的动物图像分类.html) · [课堂汇报 PPTX](slides/第__组+基于迁移学习的动物图像分类.pptx) · [代码讲解提纲](code/讲解提纲.md)

封面和文件名中的组号留空。下载后请在本地填写组号、行政班级、学号、姓名和分工，不要将个人信息传到公开仓库。报告 HTML 可离线打开，直接填写封面，再按 Ctrl+P 选择 A4、无边距、开启背景图形、关闭页眉页脚，检查预览后另存为 PDF。PPT 可直接编辑表格单元格，讲解提示在备注区。

## 训练数据：只更正有证据的原标

用分层五折的训练集样本外预测筛查 20,943 张训练图。对 [184 张分歧图](results/review_candidates.csv)逐图复核，图像证据优先于模型置信度。又隐藏标签、打乱顺序复看有处置的图片，撤回两项无法确定的修改：sheep_0937 和 sheep_1405 是同一主体的近似重复，不能仅凭颈部褶皱断言是牛。

- **29 张更正后保留**。例如牛类下的 cow_0505.jpeg 是鸡群，cow_0774.jpeg 是两只猫。
- **48 张不参加训练**。31 张是人物、物品或场景，15 张是十类以外的动物，1 张全黑，另 1 张山羊与 sheep（绵羊）的边界不明确。没有把它们强行归入模型预测类别。
- **107 张沿用原标**。同图出现多个动物、仅预测分歧或证据不足不改标。

[路径级清单及理由](corrections.csv)包含 29 项更正和 48 项排除。原图、三个工作簿及验证/测试标签均未改动。筛查无法保证其他样本全部正确。只复用冻结网络的逐图特征，不沿用原分类头；投票时核对每个分类头的训练清单 SHA-256。

## 基线与三轮优化

| 方案 | 最佳轮次 | 验证正确数（准确率） | 测试正确数（准确率） |
|---|---:|---:|---:|
| 基线：MobileNetV3-Small | 17 | 2,395（91.48%） | 2,397（91.56%） |
| 优化 1：DINOv2 全局标记 | 3 | 2,594（99.08%） | 2,589（98.89%） |
| **优化 2：全局标记 + 图块均值** | 15 | **2,595（99.12%）** | **2,590（98.93%）** |
| 优化 3：再融合卷积特征 | 15 | 2,594（99.08%） | 2,593（99.05%） |

只用验证集正确数选方案和轮次，同分取交叉熵更低者。主模型纠正基线的 202 个错误，也新增 9 个错误。28 张误判中，蝴蝶与蜘蛛互相错分 5 张。羊的召回率最低，178 / 182（97.80%）。

[验证选型](results/reviewed/selection.json) · [测试指标](results/reviewed/test.json) · [逐图预测](results/reviewed/predictions.csv) · [混淆矩阵](results/reviewed/confusion.png) · [正误样例](results/reviewed/examples.jpg) · [训练日志与分类头](results/reviewed/)

## 多模型投票

三模型为优化 1、2、3，四模型再加入同一批数据重训的基线。硬投票按票数，平票只在并列类别中比较平均概率；软投票直接平均各成员的类别概率。验证正确数相同时，先取成员更少的方案，再优先软投票。

| 规则 | 验证集 | 测试集 | 与主模型相比，测试改对 / 新错 |
|---|---:|---:|---:|
| **三模型硬投票** | **99.08%** | 98.93% | 0 / 0 |
| 三模型软投票 | 99.05% | 98.93% | 0 / 0 |
| 四模型硬投票 | 99.05% | 99.12% | 5 / 0 |
| 四模型软投票 | 98.93% | 99.05% | 6 / 3 |

[投票选择](results/reviewed/vote_selection.json) · [投票指标与配对比较](results/reviewed/vote_test.json) · [逐图投票预测](results/reviewed/vote_predictions.csv)

四模型硬投票测试集多判对 5 张，验证集少判对 2 张。其测试集配对精确检验 p = 0.0625。本次重训、投票是在初始测试结果已知后追加的实验，不是一次全新盲测，不能保证投票在新数据上更优。最初基线、三轮优化和首版改标试验保留在 [历史提交](https://github.com/damiao168/animal/tree/212783e9c48f15d4760bb542fb3585810e5149ef)，results/ 根目录为当时输出，**当前结果以 results/reviewed/ 为准**。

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

**复测本次模型**：使用已保存的分类头及修正清单，正式结果只写入 `results/reviewed/`。

```bash
python code/test.py --reviewed
python code/ensemble.py
python code/test_reviewed.py
```

**完整重训**：运行 `python code/retrain.py`，然后再执行上面三条命令。先核对更正清单，按原工作簿顺序过滤样本，用冻结网络提取逐图特征。只训练分类头，随机种子 2026、20 轮、批量 256、AdamW 和交叉熵。首次运行会生成本地 .features/ 缓存。若更换图片、划分顺序、模型或预处理，请先清空缓存。模型不使用图片名或目录名作为特征。

**历史工作流**：初次按原标签运行 `python code/train.py all`，用 `python code/audit.py` 生成五折候选清单和本地 review_pages/，只标出分歧，不自动更改标签。逐图核对后再用更正清单重训。旧版 `code/clean.py` 和无参数的 `code/test.py` 对应初次仅重训一个分类头的流程，不是当前正式结果。公开预训练语料与课程图像是否重合未经验证。
