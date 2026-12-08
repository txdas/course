#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基于预训练词向量的语义聚类可视化实验（纯 Python 版本）。

课程名称：自然语言处理实验

实验内容：
    在自然语言处理中，词向量（Word Embeddings）将离散词汇映射到连续稠密的高维
    向量空间中，使计算机能够通过向量距离衡量词义相似度。本程序采用大规模预训练
    中文词向量（Tencent AILab Embedding），结合 K-Means 聚类与 t-SNE 非线性降维，
    探究词汇在语义空间中的聚集形态，并绘制带半透明圆形包围圈的聚类图。

程序结构（对应 Notebook 的 Step 1 ~ Step 7）：
    Step 1  导入库与环境配置
    Step 2  加载预训练词向量模型并验证
    Step 3  提取多领域测试词汇的高维特征矩阵
    Step 4  高维空间 K-Means 聚类
    Step 5  t-SNE 降维到二维平面
    Step 6  可视化（带圆形透明背景包围圈）
    Step 7  主控流程 main()

运行方式：
    python 01.word2vec_clustering.py
    python 01.word2vec_clustering.py --model /path/to/xxx.bin --save clusters.png
"""

# =============================================================================
# Step 1: 导入基础科学计算与系统库
# =============================================================================
import argparse
import os

# 允许 OpenMP 重复初始化并限制底层并行线程数（必须在导入 numpy 等库之前设置）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

from typing import List, Optional, Tuple  # noqa: E402  (需在环境变量设置之后导入)

import numpy as np  # noqa: E402
import matplotlib

matplotlib.use("Agg")  # 使用非交互后端；如需弹窗显示可改为默认后端
import matplotlib.pyplot as plt  # noqa: E402

# 导入 NLP 与机器学习核心库
from gensim.models import KeyedVectors  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

# 设置 Matplotlib 字体以支持中文显示，防止负号显示为乱码
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
    "PingFang SC",
]
plt.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 全局配置
# =============================================================================
# 指定预训练词向量模型路径（请根据本地实际存储路径确认）
MODEL_FILE = os.path.abspath(
    os.path.expanduser("~/data/models/word2vec/light_Tencent_AILab_ChineseEmbedding.bin")
)

# 定义 4 个不同语义领域的测试词汇
WORDS_TO_TEST = [
    # 类别 1: 水果生鲜
    "苹果", "香蕉", "西瓜", "葡萄", "芒果",
    # 类别 2: 电子数码
    "手机", "电脑", "芯片", "算法", "服务器",
    # 类别 3: 飞禽走兽
    "老虎", "狮子", "大象", "猎鹰", "孔雀",
    # 类别 4: 情绪心理
    "快乐", "悲伤", "愤怒", "焦虑", "期待",
]

# 聚类簇数，与人工划分的语义领域数量保持一致
NUM_CLUSTERS = 4


# =============================================================================
# Step 2: 加载预训练词向量模型
# =============================================================================
def load_word_vectors(model_path: str) -> KeyedVectors:
    """加载 Gensim KeyedVectors 格式的预训练词向量模型。"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"未找到词向量文件：{model_path}，请检查路径是否正确。")

    print(f"[Info] 正在加载预训练词向量: {model_path} ...")
    # 以二进制流方式高效加载 word2vec 格式模型
    wv = KeyedVectors.load_word2vec_format(model_path, binary=True)
    print("[Info] 加载完成！")
    return wv


def verify_word_vectors(wv: KeyedVectors, test_word: str = "苹果") -> None:
    """【验证步骤 2.1 / 2.2】检查词表容量、向量维度与单个词向量形态。"""
    print(f"[Verification] 词表总词数: {len(wv):,}")
    print(f"[Verification] 词向量维度: {wv.vector_size}")

    if test_word in wv:
        vec = wv[test_word]
        print(f"[Verification] 成功检索到测试词 '{test_word}'，前 5 维特征: {vec[:5]}")
        print(f"[Verification] 向量数据类型: {vec.dtype}, 形状: {vec.shape}")
    else:
        print(f"[Warning] 测试词 '{test_word}' 未在词表中。")


# =============================================================================
# Step 3: 提取高维特征矩阵
# =============================================================================
def extract_vectors(
    wv: KeyedVectors, words: List[str]
) -> Tuple[List[str], np.ndarray]:
    """从模型中提取有效词汇及其高维特征矩阵。

    Args:
        wv: 预训练词向量模型。
        words: 候选词汇列表。

    Returns:
        (有效词汇列表, 形状为 (N, D) 的特征矩阵 X)

    Raises:
        ValueError: 所有候选词汇均不在词表中。
    """
    valid_words = []
    vectors = []

    for word in words:
        if word in wv:
            valid_words.append(word)
            vectors.append(wv[word])
        else:
            # 未登录词（OOV）直接过滤
            print(f"[Warning] 词汇 '{word}' 不在词表中，已被自动跳过。")

    if not valid_words:
        raise ValueError("输入词汇均不在模型词表中！")

    # 拼装为 (N, D) 的特征矩阵
    X = np.array(vectors)
    return valid_words, X


def verify_feature_matrix(
    X: np.ndarray, valid_words: List[str], vector_size: int
) -> None:
    """【验证步骤 3.1】验证特征矩阵的形状与完整性。"""
    print(f"[Verification] 有效提取数量: {len(valid_words)}")
    print(
        f"[Verification] 特征矩阵 X 形状: {X.shape} "
        f"(预期应为 ({len(valid_words)}, {vector_size}))"
    )
    assert X.shape[0] == len(valid_words), "特征矩阵样本数与有效词汇数不一致！"
    assert X.shape[1] == vector_size, "特征矩阵维度与模型词向量维度不一致！"
    print("[Verification] 特征矩阵提取检验通过！")


# =============================================================================
# Step 4: 高维空间 K-Means 聚类
# =============================================================================
def perform_kmeans(
    X: np.ndarray, num_clusters: int = 4, random_state: int = 42
) -> np.ndarray:
    """在高维向量空间执行 K-Means 自动聚类。

    直接在高维特征空间（例如 200 维）中以欧氏距离为度量划分簇，
    保留原始距离信息，避免降维过程中的距离失真。
    """
    kmeans = KMeans(n_clusters=num_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X)
    return cluster_labels


def report_clusters(
    valid_words: List[str], cluster_labels: np.ndarray, num_clusters: int
) -> None:
    """【验证步骤 4.1】打印聚类结果，与人工领域划分进行对照。"""
    print("\n--- K-Means 聚类簇详情 ---")
    for i in range(num_clusters):
        words_in_cluster = [
            valid_words[j]
            for j in range(len(valid_words))
            if cluster_labels[j] == i
        ]
        print(f"簇 {i + 1} ({len(words_in_cluster)} 词): {', '.join(words_in_cluster)}")


# =============================================================================
# Step 5: t-SNE 非线性流形降维
# =============================================================================
def reduce_dimensions_tsne(
    X: np.ndarray, perplexity: float = 5.0, random_state: int = 42
) -> np.ndarray:
    """使用 t-SNE 将高维特征矩阵降维至 2D 平面坐标。

    perplexity（困惑度）反映近邻点考虑的范围，需小于样本总数。
    """
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    )
    X_2d = tsne.fit_transform(X)
    return X_2d


def verify_embedding_2d(
    X_2d: np.ndarray, valid_words: List[str], show_num: int = 3
) -> None:
    """【验证步骤 5.1】检查降维矩阵形状与数值范围。"""
    print(
        f"[Verification] 降维后坐标矩阵形状: {X_2d.shape} "
        f"(预期应为 ({len(valid_words)}, 2))"
    )
    assert X_2d.shape == (len(valid_words), 2), "t-SNE 输出坐标维度异常！"
    print("[Verification] 前 3 个词汇降维后 2D 坐标示例:")
    for i in range(min(show_num, len(valid_words))):
        print(f"  {valid_words[i]}: ({X_2d[i, 0]:.4f}, {X_2d[i, 1]:.4f})")


# =============================================================================
# Step 6: 可视化（带圆形透明背景包围圈）
# =============================================================================
def plot_clusters(
    valid_words: List[str],
    X_2d: np.ndarray,
    cluster_labels: np.ndarray,
    title: str = "预训练词向量语义聚类与 t-SNE 可视化",
    save_path: Optional[str] = None,
) -> "plt.Figure":
    """绘制 2D 散点图，基于簇中心与最远距离绘制圆形透明虚线背景包围圈。

    圆形包围圈算法：
        1. 计算同一簇内所有二维点均值作为聚类几何中心 mu。
        2. 计算簇内各点到几何中心的最大欧氏距离 R = max_i ||x_i - mu||。
        3. 将半径适当扩展（1.35 * R），用带透明度的虚线圆（plt.Circle）绘制边界。
    """
    fig, ax = plt.subplots(figsize=(12, 9), dpi=120)

    unique_labels = np.unique(cluster_labels)
    num_clusters = len(unique_labels)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    for cluster_id in range(num_clusters):
        points = X_2d[cluster_labels == cluster_id]
        if len(points) == 0:
            continue

        cluster_color = colors[cluster_id % len(colors)]

        # 1. 计算簇中心与最远距离半径
        center = points.mean(axis=0)
        distances = np.linalg.norm(points - center, axis=1)

        # 适当放大半径，确保将所有点囊括其中，并设置保底半径
        max_dist = np.max(distances) if len(distances) > 0 else 0
        radius = max(max_dist * 1.35, 1.5)

        # 2. 绘制透明虚线圆形背景包围圈（置于底层 zorder=1）
        circle = plt.Circle(
            center,
            radius,
            color=cluster_color,
            fill=True,
            alpha=0.12,
            linestyle="--",
            linewidth=1.5,
            zorder=1,
        )
        ax.add_patch(circle)

        # 3. 绘制簇内散点（置于中层 zorder=3）
        ax.scatter(
            points[:, 0],
            points[:, 1],
            c=cluster_color,
            label=f"簇 {cluster_id + 1}",
            s=120,
            alpha=0.9,
            edgecolors="k",
            zorder=3,
        )

    # 4. 标注词汇文本（置于顶层 zorder=4）
    for i, word in enumerate(valid_words):
        ax.annotate(
            word,
            xy=(X_2d[i, 0], X_2d[i, 1]),
            xytext=(6, 3),
            textcoords="offset points",
            fontsize=14,
            alpha=0.95,
            zorder=4,
        )

    ax.set_title(title, fontsize=18, pad=15)
    ax.set_xlabel("t-SNE 维度 1", fontsize=14)
    ax.set_ylabel("t-SNE 维度 2", fontsize=14)
    ax.legend(title="K-Means 类别", title_fontsize=13, loc="best", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.5, zorder=0)

    # 自动调整坐标范围
    ax.autoscale_view()
    plt.tight_layout()

    # 保存图片（若指定了路径），否则仅保留在内存中
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Info] 聚类可视化图已保存至: {save_path}")

    return fig


# =============================================================================
# Step 7: 主控管道函数（一键运行与复现）
# =============================================================================
def run_word_embedding(
    model_path: str,
    target_words: List[str],
    num_clusters: int = 4,
    save_path: Optional[str] = None,
    show: bool = False,
) -> None:
    """整合整个实验流程的主控管道函数：加载 -> 提特征 -> 聚类 -> 降维 -> 绘图。"""
    print("=== 开始执行词向量聚类与降维可视化全流程 ===")

    # 1. 加载模型并验证
    wv = load_word_vectors(model_path)
    verify_word_vectors(wv)

    # 2. 提取特征并验证
    valid_words, X = extract_vectors(wv, target_words)
    verify_feature_matrix(X, valid_words, wv.vector_size)

    # 3. 高维空间 K-Means 聚类
    cluster_labels = perform_kmeans(X, num_clusters=num_clusters)
    print(f"[Verification] 聚类标签数组形状: {cluster_labels.shape}")
    report_clusters(valid_words, cluster_labels, num_clusters)

    # 4. t-SNE 降维（困惑度取 min(5.0, 样本数 - 1)）
    perplexity = min(5.0, float(len(valid_words) - 1))
    X_2d = reduce_dimensions_tsne(X, perplexity=perplexity)
    verify_embedding_2d(X_2d, valid_words)

    # 5. 可视化绘制
    plot_clusters(valid_words, X_2d, cluster_labels, save_path=save_path)
    if show:
        # 交互模式下弹窗展示（非交互后端调用 show 无效果）
        plt.show()
    else:
        plt.close("all")

    print("=== 实验流程执行完毕！===")


def parse_args() -> argparse.Namespace:
    """解析命令行参数，便于替换模型路径与测试词库。"""
    parser = argparse.ArgumentParser(
        description="基于预训练词向量的语义聚类与 t-SNE 可视化实验"
    )
    parser.add_argument(
        "--model",
        default=MODEL_FILE,
        help="预训练词向量 .bin 文件路径",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=NUM_CLUSTERS,
        help=f"K-Means 聚类簇数（默认 {NUM_CLUSTERS}）",
    )
    parser.add_argument(
        "--save",
        default="word2vec_clusters.png",
        help="可视化图片保存路径（默认 word2vec_clusters.png）",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="绘制后弹窗显示图片（需要交互式图形后端）",
    )
    return parser.parse_args()


def main() -> None:
    """程序入口。"""
    # 【验证步骤 1.1】检查基础库环境
    print(f"[Info] 环境配置成功！NumPy 版本: {np.__version__}")

    args = parse_args()
    run_word_embedding(
        model_path=args.model,
        target_words=WORDS_TO_TEST,
        num_clusters=args.clusters,
        save_path=args.save,
        show=args.show,
    )


if __name__ == "__main__":
    main()
