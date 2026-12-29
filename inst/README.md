# 用 InST 权重生成指定样本

此步骤独立于 CCSR 检索。需要数据包中的 `core/index.csv`、`images/sources.tar`、`weights/inst/`，以及 CUDA、Stable Diffusion v1.4 原始检查点和 OpenAI CLIP ViT-L/14。以下命令从代码根目录运行。使用独立的预处理环境，保留与主流程匹配的 NVIDIA PyTorch 和 torchvision。

## 准备官方依赖

在 [CompVis 的模型页](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original) 获取 `sd-v1-4.ckpt`。脚本在加载前验证该文件的 SHA-256。首次启动时 Transformers 会读取 [CLIP](https://huggingface.co/openai/clip-vit-large-patch14) 的模型与处理器。

```bash
git clone https://github.com/zyxElsa/InST.git ../InST
git -C ../InST checkout 71a8f015a37c3a51d307354f69e4db9cbf8f8b27
git -C ../InST apply "$PWD/inst/compat.patch"
git clone https://github.com/CompVis/taming-transformers.git ../taming-transformers
git -C ../taming-transformers checkout 3ba01b241669f5ade541ce990f7650a3b8f65318
git clone https://github.com/openai/CLIP.git ../openai-CLIP
git -C ../openai-CLIP checkout d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
python -m pip install -r inst/requirements.txt
export PYTHONPATH="$(realpath ../taming-transformers):$(realpath ../openai-CLIP)"
python reproduce.py inst
mkdir -p ../sources
tar -xf ../hf/images/sources.tar -C ../sources
```

`compat.patch` 适配上述 InST 版本的 Lightning 导入、CLIP 文本编码及图像输入处理。仅需对干净的指定版本应用一次。

## 生成和核对

```bash
python inst/render.py --inst ../InST --sd ../sd-v1-4.ckpt --sources ../sources \
  --split queries --style 0 --limit 20 --batch-size 20
```

脚本按画风与参考画编号选取 `weights/inst/style_XX_YY.pt`，将 `attention` 加载到 `embedding_manager.attention`。原图和参考画按索引核对后，使用逐图种子、0.5 强度与 50 步 DDIM 调度生成。输出写入 `rendered/<split>/`，可用 `--out` 改位置。

- `queries` 按生成时的顺序交错处理三组查询。也可指定 `train`、`main_gallery`、`gallery`、`query0`、`query1`、`query2`。去掉 `--style` 和 `--limit` 可生成该划分内全部样本。
- `exact` 表示生成的 JPEG 与索引哈希一致。`different JPEG` 表示文件字节有差异。批次大小、样本在批次中的位置、GPU 与软件版本均会影响结果。部分划分只保留生成池的子集，不能完整还原当时的批次。核对检索输入请使用数据包中的归档图像及冻结特征。
