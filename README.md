# Neighbor2Neighbor 图像去噪项目 (Week 9 Assignment)

本项目是基于 **Neighbor2Neighbor (N2N)** 算法的自监督图像去噪实现。该算法的优势在于无需干净的图像对（Noisy-Clean Pairs），仅需单张带噪图像即可完成高性能去噪模型的训练。

## 1\. 算法原理

Neighbor2Neighbor 是一种自监督学习框架，其核心思想是利用自然图像的空间相关性：

  * **空间下采样 (Spatial Downsampling)**：将一张带噪图像通过 $2 \times 2$ 网格下采样，生成两张在内容上高度相似、但噪声分布独立的子图（Subgraphs）。
  * **自监督训练**：利用这两张子图构造类似于 Noise2Noise 的训练对。
  * **损失函数**：结合了 **重构损失 (Reconstruction Loss)** 和 **正则化损失 (Regularization Loss)**，有效防止网络学习到恒等映射（Identity Mapping），并在保持细节的同时抑制噪声。

## 2\. 功能特性

  * **自监督学习**：完全不需要 Ground Truth 图像。
  * **盲去噪训练**：支持在 $[10, 75]$ 噪声水平区间内进行盲训练，模型泛化能力强。
  * **硬件优化**：针对 **RTX 5070 Laptop GPU** 进行优化，支持大 Batch Size (64+)。
  * **内存预加载 (In-Memory Caching)**：针对高分辨率数据集（如 DIV2K）设计，消除硬盘 I/O 瓶颈，训练速度提升 10 倍以上。
  * **无 Torchvision 依赖**：解决了特定环境下 `torchvision::nms` 算子不兼容导致的崩溃问题。

## 3\. 环境配置

本项目使用 Python 3.11 及自定义 PyTorch 环境。

### 安装步骤

1.  **创建环境**：
    ```bash
    conda create -n n2n_env python=3.11 -y
    conda activate n2n_env
    ```
2.  **安装核心引擎 (GPU版)**：
    使用本地下载的 `.whl` 文件安装（适配 CUDA 12.1+）：
    ```bash
    pip install "D:\torch-2.12.0.dev20260329+cu128-cp311-cp311-win_amd64.whl"
    ```
3.  **补齐依赖库**：
    ```bash
    pip install numpy opencv-python matplotlib scikit-image tqdm pillow -i https://pypi.tuna.tsinghua.edu.cn/simple
    ```

## 4\. 数据集准备

项目默认支持 **DIV2K** 数据集，建议存放路径如下：

  * 训练集：`D:\PPT\Neighbor2Neighbor\DIV2K_train_HR`
  * 验证集：`D:\PPT\Neighbor2Neighbor\DIV2K_valid_HR`

## 5\. 快速开始

直接运行主程序开始训练并生成实验报告数据：

```bash
python main_div2k.py
```

训练完成后，对比图将自动保存至 `./n2n_results` 文件夹。

## 6\. 实验结果 (DIV2K)

以下为在 DIV2K 验证集上测试的平均指标（由 RTX 5070 训练 30 Epoch 得出）：

| 噪声水平 ($\sigma$) | PSNR (dB) | SSIM |
| :--- | :--- | :--- |
| **$\sigma=15$** | 26.80 | 0.6662 |
| **$\sigma=25$** | 23.11 | 0.4970 |
| **$\sigma=50$** | 17.76 | 0.2837 |
| **$\sigma=75$** | 14.68 | 0.1862 |

## 7\. 结果展示

训练脚本会自动生成拼接对比图（左：原图 | 中：带噪图 | 右：N2N去噪图）：

## 8\. 贡献

  * **作者**：Linhongqin
  * **所属**：西南石油大学 - 计算机与软件学院
