# CCSR-org-0

V733 固定配置，支持直接加载末步权重、从冻结特征训练和按归档排名重算 Table 1、2、4。十条基线使用各自的 Top-10 排名计算指标。第三方基线推理程序和主干模型不随包分发。

## 选择运行方式

从代码根目录执行。默认从相邻的 `../hf/` 读取数据，其他位置用 `--data /path/to/dataset` 指向包含 `core/` 的目录。已有本地文件可跳过下载。

| 目的 | 数据目录中的必需文件 | 运行命令 |
|---|---|---|
| 加载 20 个模型并重新检索 | `core/`、`weights/ccsr/` | `python reproduce.py pretrained --gpus 0` |
| 从冻结特征重新训练与评测 | `core/` | `python reproduce.py all --gpus 0` |
| 从归档排名重算指标 | `core/index.csv`、`core/baselines.npz`、`replay/ranks.npz` | `python reproduce.py replay` |
| 校验图像 | `core/index.csv`、`images/` | `python reproduce.py images` |
| 校验 81 份 InST 注意力参数 | `weights/inst/` | `python reproduce.py inst` |

从 Hugging Face 下载时，在 Bash 中输入发布页的数据集 ID，按用途选择一条下载命令。直接评测约需 1.62 GiB，训练约需 1.46 GiB。原图、生成图、InST 和归档排名均可独立下载。

```bash
python -m pip install -U huggingface_hub
read -r -p "Hugging Face 数据集 ID（组织名/数据集名） " DATASET
# 加载发布权重
hf download "$DATASET" --repo-type dataset --include 'core/*' 'weights/ccsr/*' --local-dir ../hf
# 重新训练
hf download "$DATASET" --repo-type dataset --include 'core/*' --local-dir ../hf
# 仅复核排名
hf download "$DATASET" --repo-type dataset --include core/index.csv core/baselines.npz replay/ranks.npz --local-dir ../hf
# 可选图像和 InST 参数
hf download "$DATASET" --repo-type dataset --include core/index.csv 'images/*' 'weights/inst/*' --local-dir ../hf
```

## 安装与评测

使用 Linux 和 Python 3.12。`requirements.txt` 包含 NumPy 和 PyMuPDF。按排名复核和校验数据无需 PyTorch。直接推理和训练需先准备 PyTorch，训练需要 CUDA Graph 和 fused Adam。参考环境为 [NVIDIA PyTorch 26.08](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-08.html)、PyTorch `2.14.0a0+4fdf77b940.nv26.08`、CUDA 13.4、L20D。

```bash
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py pretrained --gpus 0
```

没有 GPU 时可在 Python 3.12 环境用以下命令直接推理。此模式也会重新拟合判别器，运行检索、融合与重排，不读取 `replay/`。不同 GPU、CPU 和 PyTorch 版本可能产生浮点差异。

```bash
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python reproduce.py pretrained --cpu
```

也可从代码根目录运行容器，将最后一条命令的 `pretrained` 换成 `all` 即可从头训练。

```bash
docker run --rm --gpus all --shm-size=4g \
  -v "$PWD:/work/git" -v "$(realpath ../hf):/work/hf:ro" -w /work/git \
  nvcr.io/nvidia/pytorch:26.08-py3 \
  bash -lc 'python -m pip install -r requirements.txt && python reproduce.py pretrained --gpus 0'
```

## 训练和输出

- `all` 顺序执行 `train` 和 `evaluate`。多卡示例为 `python reproduce.py all --gpus 0,1,2,3,4,5,6,7`。每张卡独立训练一个模型，评测使用第一张卡。重跑时校验并跳过已完成的模型，中断的单个模型从头训练。
- `config.json` 固定种子 23、42、137、1009、20261224。每个种子训练 CCSR、w/o PR、w/o RE 和 w/o CO。门控预训练 500 步，随后与检索模型联合更新 20,000 步。末步模型保存在 `output/runs/<seed>/<variant>/`。
- 表 1、2 使用 `main_gallery` 和 `query0`。表 4 使用 `gallery` 和 `query1`、`query2`。两套数据共用同一组模型与检索参数。先分别评测，再对种子和查询组等权平均。AP@k 按前 k 项中实际命中数归一，无命中记零。Recall@k 统计至少命中一次的查询比例。
- 直接评测、重新训练、按排名复核的默认输出目录分别为 `pretrained/`、`output/`、`replay/`。可用 `--out` 自定义。程序生成逐种子 CSV、汇总 JSON 和三表 PDF，自动对照 [参考指标](results/metrics.json)。加 `--no-pdf` 可关闭制表。之后可用 `python reproduce.py report --out pretrained` 从已有的 JSON 制表。

## 样本定位与可选生成

`core/index.csv` 记录特征文件、行号、原始 COCO 文件名、WikiArt 实验文件名、生成图名及 SHA-256。字段说明见数据包 README。原图和生成图均可通过 `python reproduce.py images` 校验。用自训参数重新生成指定样本见 [InST 使用说明](inst/README.md)。主流程从冻结的 ImageBind、InternVL 和 T5 特征开始，不包含重新提取这些特征的步骤。
