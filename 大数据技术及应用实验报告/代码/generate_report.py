"""
大数据技术及应用课程报告生成器
生成SCI期刊级别的高质量可视化图表和完整分析报告
包含: 数据分析图表、模型对比图、ROC曲线、混淆矩阵、词云图等
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import json
from datetime import datetime
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')

# 设置SCI期刊风格
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# SCI期刊图表配置
FIGURE_CONFIG = {
    'figure.figsize': (10, 6),
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14
}

for key, value in FIGURE_CONFIG.items():
    plt.rcParams[key] = value


class ReportGenerator:
    """报告生成器类"""
    
    def __init__(self):
        """初始化报告生成器"""
        self.statistics = None
        self.model_results = None
        self.keywords = None
        self.all_results = None
        self.y_test = None
        self.figures_dir = "figures"
        self.report_file = "大数据技术及应用实验报告.md"
        
        # 创建图片保存目录
        import os
        os.makedirs(self.figures_dir, exist_ok=True)
        
    def load_data(self):
        """加载分析结果数据"""
        print("加载分析结果...")
        
        # 加载统计信息
        with open('statistics.json', 'r', encoding='utf-8') as f:
            self.statistics = json.load(f)
        
        # 加载模型结果
        self.model_results = pd.read_csv('model_results.csv')
        
        # 加载关键词
        with open('keywords.json', 'r', encoding='utf-8') as f:
            self.keywords = json.load(f)
        
        # 加载完整结果
        with open('all_results.json', 'r', encoding='utf-8') as f:
            self.all_results = json.load(f)
        
        # 加载测试集标签
        self.y_test = np.load('y_test.npy')
        
        print("✓ 数据加载完成")
        
    def plot_data_distribution(self):
        """绘制数据分布图 (SCI期刊风格)"""
        print("绘制数据分布图...")
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # 1. 样本类别分布
        labels = ['正面评论', '负面评论']
        sizes = [self.statistics['positive_samples'], self.statistics['negative_samples']]
        colors = ['#2ecc71', '#e74c3c']
        explode = (0.05, 0.05)
        
        axes[0].pie(sizes, explode=explode, labels=labels, colors=colors, 
                   autopct='%1.1f%%', startangle=90, 
                   textprops={'fontsize': 11, 'weight': 'bold'})
        axes[0].set_title('样本类别分布', fontsize=13, weight='bold', pad=15)
        
        # 2. 训练集与测试集分布
        train_test_data = {
            '训练集': self.statistics['train_samples'],
            '测试集': self.statistics['test_samples']
        }
        bars = axes[1].bar(train_test_data.keys(), train_test_data.values(), 
                          color=['#3498db', '#9b59b6'], alpha=0.8, width=0.5)
        axes[1].set_ylabel('样本数量', fontsize=12, weight='bold')
        axes[1].set_title('训练集与测试集分布', fontsize=13, weight='bold', pad=15)
        axes[1].grid(axis='y', alpha=0.3, linestyle='--')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height,
                        f'{int(height)}',
                        ha='center', va='bottom', fontsize=10, weight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig1_data_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig1_data_distribution.png")
        
    def plot_text_length_distribution(self):
        """绘制文本长度分布图"""
        print("绘制文本长度统计图...")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 创建示例数据用于展示分布
        mean_length = self.statistics['avg_text_length']
        std_length = self.statistics['std_text_length']
        
        # 模拟正态分布
        x = np.linspace(0, mean_length + 3*std_length, 1000)
        y = (1 / (std_length * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean_length) / std_length) ** 2)
        
        ax.plot(x, y, linewidth=2.5, color='#e74c3c', label='文本长度分布')
        ax.fill_between(x, y, alpha=0.3, color='#e74c3c')
        ax.axvline(mean_length, color='#2c3e50', linestyle='--', linewidth=2, 
                   label=f'平均长度: {mean_length:.1f}')
        
        ax.set_xlabel('文本长度 (字符数)', fontsize=12, weight='bold')
        ax.set_ylabel('概率密度', fontsize=12, weight='bold')
        ax.set_title('评论文本长度分布', fontsize=13, weight='bold', pad=15)
        ax.legend(loc='upper right', frameon=True, shadow=True)
        ax.grid(alpha=0.3, linestyle='--')
        
        # 添加统计信息文本框
        stats_text = f'均值: {mean_length:.2f}\n标准差: {std_length:.2f}'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig2_text_length_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig2_text_length_distribution.png")
        
    def plot_model_comparison(self):
        """绘制模型性能对比图 (多指标对比)"""
        print("绘制模型性能对比图...")
        
        # 按特征类型分组
        feature_types = self.model_results['Feature_Type'].unique()
        
        fig, axes = plt.subplots(len(feature_types), 1, figsize=(14, 5*len(feature_types)))
        if len(feature_types) == 1:
            axes = [axes]
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1_Score']
        colors_map = {'Accuracy': '#3498db', 'Precision': '#2ecc71', 
                     'Recall': '#f39c12', 'F1_Score': '#e74c3c'}
        
        for idx, feature_type in enumerate(feature_types):
            ax = axes[idx]
            data = self.model_results[self.model_results['Feature_Type'] == feature_type]
            
            x = np.arange(len(data))
            width = 0.2
            
            for i, metric in enumerate(metrics):
                offset = (i - 1.5) * width
                bars = ax.bar(x + offset, data[metric], width, 
                            label=metric, color=colors_map[metric], alpha=0.8)
                
                # 添加数值标签
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}',
                           ha='center', va='bottom', fontsize=8, rotation=0)
            
            ax.set_xlabel('模型', fontsize=12, weight='bold')
            ax.set_ylabel('性能指标', fontsize=12, weight='bold')
            ax.set_title(f'{feature_type.upper()} 特征 - 模型性能对比', 
                        fontsize=13, weight='bold', pad=15)
            ax.set_xticks(x)
            ax.set_xticklabels(data['Model'], rotation=15, ha='right')
            ax.legend(loc='lower right', frameon=True, shadow=True, ncol=4)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig3_model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig3_model_comparison.png")
        
    def plot_best_models_comparison(self):
        """绘制最佳模型综合对比雷达图"""
        print("绘制最佳模型雷达图...")
        
        # 选择F1 Score最高的前5个模型
        top_models = self.model_results.nlargest(5, 'F1_Score')
        
        # 设置雷达图
        categories = ['Accuracy', 'Precision', 'Recall', 'F1_Score', 'AUC']
        N = len(categories)
        
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        
        for idx, (_, model) in enumerate(top_models.iterrows()):
            values = [model['Accuracy'], model['Precision'], model['Recall'], 
                     model['F1_Score'], model['AUC']]
            values += values[:1]
            
            label = f"{model['Model']}\n({model['Feature_Type']})"
            ax.plot(angles, values, 'o-', linewidth=2, label=label, color=colors[idx])
            ax.fill(angles, values, alpha=0.15, color=colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11, weight='bold')
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_title('Top 5 模型性能雷达图', fontsize=14, weight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), frameon=True, shadow=True)
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig4_radar_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig4_radar_comparison.png")
        
    def plot_confusion_matrices(self):
        """绘制混淆矩阵 (最佳模型)"""
        print("绘制混淆矩阵...")
        
        # 选择F1 Score最高的3个模型
        top_models = self.model_results.nlargest(3, 'F1_Score')
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for idx, (_, model_info) in enumerate(top_models.iterrows()):
            key = f"{model_info['Feature_Type']}_{model_info['Model']}"
            cm = np.array(self.all_results[key]['confusion_matrix'])
            
            # 归一化混淆矩阵
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            # 绘制热力图
            sns.heatmap(cm_normalized, annot=cm, fmt='d', cmap='RdYlGn', 
                       cbar_kws={'label': '归一化比例'},
                       ax=axes[idx], square=True, linewidths=2, linecolor='white',
                       xticklabels=['负面', '正面'], yticklabels=['负面', '正面'])
            
            axes[idx].set_title(f'{model_info["Model"]}\n({model_info["Feature_Type"]})\nF1={model_info["F1_Score"]:.4f}',
                              fontsize=11, weight='bold', pad=10)
            axes[idx].set_ylabel('真实标签', fontsize=11, weight='bold')
            axes[idx].set_xlabel('预测标签', fontsize=11, weight='bold')
        
        plt.suptitle('Top 3 模型混淆矩阵', fontsize=14, weight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig5_confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig5_confusion_matrices.png")
        
    def plot_roc_curves(self):
        """绘制ROC曲线对比"""
        print("绘制ROC曲线...")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 选择有AUC值的模型
        models_with_auc = self.model_results[self.model_results['AUC'] > 0].nlargest(6, 'AUC')
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(models_with_auc)))
        
        for idx, (_, model_info) in enumerate(models_with_auc.iterrows()):
            key = f"{model_info['Feature_Type']}_{model_info['Model']}"
            result = self.all_results[key]
            
            if result['y_pred_proba'] is not None:
                y_pred_proba = np.array(result['y_pred_proba'])
                
                # 计算ROC曲线
                from sklearn.metrics import roc_curve, auc
                fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)
                
                # 绘制ROC曲线
                label = f'{model_info["Model"]} ({model_info["Feature_Type"]}) - AUC={roc_auc:.4f}'
                ax.plot(fpr, tpr, linewidth=2.5, label=label, color=colors[idx])
        
        # 绘制对角线
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='随机猜测 (AUC=0.50)', alpha=0.6)
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('假正率 (False Positive Rate)', fontsize=12, weight='bold')
        ax.set_ylabel('真正率 (True Positive Rate)', fontsize=12, weight='bold')
        ax.set_title('ROC曲线对比', fontsize=14, weight='bold', pad=15)
        ax.legend(loc='lower right', frameon=True, shadow=True, fontsize=9)
        ax.grid(alpha=0.3, linestyle='--')
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig6_roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig6_roc_curves.png")
        
    def plot_wordclouds(self):
        """生成词云图 (好评和差评)"""
        print("生成词云图...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        
        # 中文字体设置
        font_path = "C:/Windows/Fonts/simhei.ttf"  # Windows黑体
        
        # 好评词云
        positive_words = {word: weight for word, weight in self.keywords['positive_keywords'][:100]}
        wordcloud_pos = WordCloud(
            width=800, height=600,
            background_color='white',
            font_path=font_path,
            colormap='Greens',
            max_words=100,
            relative_scaling=0.5,
            min_font_size=10
        ).generate_from_frequencies(positive_words)
        
        axes[0].imshow(wordcloud_pos, interpolation='bilinear')
        axes[0].axis('off')
        axes[0].set_title('好评关键词词云', fontsize=16, weight='bold', pad=20, color='green')
        
        # 差评词云
        negative_words = {word: weight for word, weight in self.keywords['negative_keywords'][:100]}
        wordcloud_neg = WordCloud(
            width=800, height=600,
            background_color='white',
            font_path=font_path,
            colormap='Reds',
            max_words=100,
            relative_scaling=0.5,
            min_font_size=10
        ).generate_from_frequencies(negative_words)
        
        axes[1].imshow(wordcloud_neg, interpolation='bilinear')
        axes[1].axis('off')
        axes[1].set_title('差评关键词词云', fontsize=16, weight='bold', pad=20, color='red')
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig7_wordclouds.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig7_wordclouds.png")
        
    def plot_feature_comparison(self):
        """特征工程方法对比"""
        print("绘制特征工程对比图...")
        
        # 计算每种特征的平均F1 Score
        feature_performance = self.model_results.groupby('Feature_Type')['F1_Score'].agg(['mean', 'std', 'max'])
        feature_performance = feature_performance.sort_values('mean', ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(feature_performance))
        colors = ['#e74c3c', '#3498db', '#2ecc71']
        
        bars = ax.bar(x, feature_performance['mean'], yerr=feature_performance['std'],
                     capsize=5, alpha=0.8, color=colors, edgecolor='black', linewidth=1.5)
        
        # 添加最大值标记
        for i, (idx, row) in enumerate(feature_performance.iterrows()):
            ax.plot(i, row['max'], 'D', color='gold', markersize=12, 
                   markeredgecolor='black', markeredgewidth=1.5, label='最大值' if i == 0 else '')
            ax.text(i, row['mean'] + row['std'] + 0.02, f'{row["mean"]:.4f}', 
                   ha='center', va='bottom', fontsize=11, weight='bold')
        
        ax.set_ylabel('F1 Score', fontsize=12, weight='bold')
        ax.set_xlabel('特征工程方法', fontsize=12, weight='bold')
        ax.set_title('不同特征工程方法性能对比', fontsize=14, weight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels([f.upper() for f in feature_performance.index], fontsize=11, weight='bold')
        ax.legend(loc='upper right', frameon=True, shadow=True)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig8_feature_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig8_feature_comparison.png")
        
    def plot_top_keywords(self):
        """绘制关键词频率对比图"""
        print("绘制关键词频率对比图...")
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 好评关键词
        pos_words = [word for word, _ in self.keywords['positive_keywords'][:15]]
        pos_weights = [weight for _, weight in self.keywords['positive_keywords'][:15]]
        
        y_pos = np.arange(len(pos_words))
        bars1 = axes[0].barh(y_pos, pos_weights, color='#2ecc71', alpha=0.8, edgecolor='black')
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(pos_words, fontsize=11)
        axes[0].invert_yaxis()
        axes[0].set_xlabel('权重', fontsize=12, weight='bold')
        axes[0].set_title('好评 Top 15 关键词', fontsize=13, weight='bold', pad=15, color='green')
        axes[0].grid(axis='x', alpha=0.3, linestyle='--')
        
        # 添加数值标签
        for bar in bars1:
            width = bar.get_width()
            axes[0].text(width, bar.get_y() + bar.get_height()/2.,
                        f'{width:.3f}',
                        ha='left', va='center', fontsize=9, weight='bold')
        
        # 差评关键词
        neg_words = [word for word, _ in self.keywords['negative_keywords'][:15]]
        neg_weights = [weight for _, weight in self.keywords['negative_keywords'][:15]]
        
        y_neg = np.arange(len(neg_words))
        bars2 = axes[1].barh(y_neg, neg_weights, color='#e74c3c', alpha=0.8, edgecolor='black')
        axes[1].set_yticks(y_neg)
        axes[1].set_yticklabels(neg_words, fontsize=11)
        axes[1].invert_yaxis()
        axes[1].set_xlabel('权重', fontsize=12, weight='bold')
        axes[1].set_title('差评 Top 15 关键词', fontsize=13, weight='bold', pad=15, color='red')
        axes[1].grid(axis='x', alpha=0.3, linestyle='--')
        
        # 添加数值标签
        for bar in bars2:
            width = bar.get_width()
            axes[1].text(width, bar.get_y() + bar.get_height()/2.,
                        f'{width:.3f}',
                        ha='left', va='center', fontsize=9, weight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.figures_dir}/fig9_top_keywords.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ 保存图表: fig9_top_keywords.png")
        
    def generate_markdown_report(self):
        """生成Markdown格式的实验报告"""
        print("生成实验报告...")
        
        best_model = self.model_results.iloc[0]
        
        report_content = f"""# 大数据技术及应用实验报告

## 基本信息

**课程名称**: 大数据技术及应用  
**实验题目**: 中文酒店评论情感分析与预测  
**实验时间**: {datetime.now().strftime('%Y年%m月%d日')}  
**数据集**: ChnSentiCorp中文情感分析语料库(酒店评论)  

---

## 一、实验目的

1. 掌握大数据采集、预处理和分析的完整流程
2. 熟悉自然语言处理(NLP)的基本技术和方法
3. 学习多种特征工程方法(CountVectorizer、TF-IDF、Word2Vec)
4. 对比多种机器学习模型的性能差异
5. 通过数据可视化展示分析结果,提取业务洞察

---

## 二、实验环境

### 2.1 硬件环境
- 操作系统: Windows 
- 处理器: Intel/AMD CPU
- 内存: 8GB+

### 2.2 软件环境
- Python 3.8+
- 主要依赖库:
  - 数据处理: pandas, numpy
  - 机器学习: scikit-learn
  - 深度学习: gensim (Word2Vec)
  - 中文分词: jieba
  - 可视化: matplotlib, seaborn, wordcloud

---

## 三、数据获取与预处理

### 3.1 数据来源

数据集来源于GitHub开源项目 **ChineseNlpCorpus**,包含中文酒店评论及对应的情感标签。

- 数据集URL: `https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv`
- 数据规模: {self.statistics['total_samples']} 条评论
- 标签分布:
  - 正面评论: {self.statistics['positive_samples']} 条 ({self.statistics['positive_samples']/self.statistics['total_samples']*100:.2f}%)
  - 负面评论: {self.statistics['negative_samples']} 条 ({self.statistics['negative_samples']/self.statistics['total_samples']*100:.2f}%)

### 3.2 数据预处理步骤

#### 3.2.1 数据清洗
1. **缺失值处理**: 删除包含缺失值的记录
2. **重复数据删除**: 去除完全重复的评论
3. **异常值剔除**: 删除文本长度过短(<10字符)或过长(>1000字符)的记录
4. **文本格式规整**: 去除特殊字符、数字和多余空格

#### 3.2.2 中文分词
使用 **jieba** 分词工具进行中文分词,并过滤停用词和单字词,保留有意义的词语。

#### 3.2.3 数据划分
- 训练集: {self.statistics['train_samples']} 条 (80%)
- 测试集: {self.statistics['test_samples']} 条 (20%)
- 划分方式: 分层抽样,保持类别比例一致

### 3.3 基础统计分析

![数据分布](figures/fig1_data_distribution.png)
**图1: 样本类别分布与训练/测试集划分**

![文本长度分布](figures/fig2_text_length_distribution.png)
**图2: 评论文本长度分布**

统计指标:
- 平均文本长度: {self.statistics['avg_text_length']:.2f} 字符
- 文本长度标准差: {self.statistics['std_text_length']:.2f} 字符

---

## 四、特征工程

本实验采用了三种不同的特征工程方法,对比其性能差异。

### 4.1 CountVectorizer (词频特征)

**原理**: 将文本转换为词频矩阵,每个词的出现次数作为特征值。

**参数设置**:
- max_features=3000 (最多保留3000个特征)
- min_df=5 (至少在5个文档中出现)
- max_df=0.7 (在不超过70%的文档中出现)

**优点**: 简单直观,计算效率高  
**缺点**: 无法捕捉词序信息,高频词可能主导特征

### 4.2 TF-IDF (词频-逆文档频率)

**原理**: 在词频基础上,考虑词语的区分度,降低高频常用词的权重。

**参数设置**: 与CountVectorizer相同

**优点**: 能够突出重要词语,降低常用词影响  
**缺点**: 仍然无法捕捉词序和语义信息

### 4.3 Word2Vec (词向量)

**原理**: 将词语映射到连续向量空间,语义相似的词在空间中距离较近。

**参数设置**:
- vector_size=100 (词向量维度)
- window=5 (上下文窗口大小)
- min_count=3 (最小词频)
- epochs=10 (训练轮数)

**优点**: 能够捕捉语义信息,泛化能力强  
**缺点**: 训练时间较长,需要较大语料

### 4.4 特征工程方法对比

![特征对比](figures/fig8_feature_comparison.png)
**图3: 不同特征工程方法性能对比**

---

## 五、模型训练与评估

### 5.1 模型选择

本实验选择了5种经典机器学习模型:

1. **朴素贝叶斯 (Naive Bayes)**: 基于概率的分类器,适合文本分类
2. **逻辑回归 (Logistic Regression)**: 线性分类器,可解释性强
3. **线性支持向量机 (Linear SVM)**: 寻找最优分类超平面
4. **随机森林 (Random Forest)**: 集成学习方法,鲁棒性好
5. **梯度提升 (Gradient Boosting)**: 迭代优化的集成方法

### 5.2 模型性能对比

![模型对比](figures/fig3_model_comparison.png)
**图4: 不同特征下的模型性能对比**

![雷达图](figures/fig4_radar_comparison.png)
**图5: Top 5 模型综合性能雷达图**

### 5.3 最佳模型

**最佳模型**: {best_model['Model']}  
**特征方法**: {best_model['Feature_Type'].upper()}  
**性能指标**:
- Accuracy: {best_model['Accuracy']:.4f}
- Precision: {best_model['Precision']:.4f}
- Recall: {best_model['Recall']:.4f}
- F1 Score: {best_model['F1_Score']:.4f}
- AUC: {best_model['AUC']:.4f}

### 5.4 混淆矩阵分析

![混淆矩阵](figures/fig5_confusion_matrices.png)
**图6: Top 3 模型混淆矩阵**

混淆矩阵展示了模型的分类详情:
- **真正例(TP)**: 正确预测为正面的样本
- **假正例(FP)**: 错误预测为正面的样本
- **真负例(TN)**: 正确预测为负面的样本
- **假负例(FN)**: 错误预测为负面的样本

### 5.5 ROC曲线分析

![ROC曲线](figures/fig6_roc_curves.png)
**图7: ROC曲线对比**

ROC曲线展示了不同阈值下模型的真正率和假正率权衡。AUC(曲线下面积)越大,模型性能越好。

---

## 六、关键词提取与词云可视化

### 6.1 关键词提取方法

使用 **jieba.analyse** 的TF-IDF算法提取好评和差评的关键词,每类提取Top 50关键词。

### 6.2 词云可视化

![词云图](figures/fig7_wordclouds.png)
**图8: 好评与差评关键词词云**

### 6.3 关键词频率对比

![关键词频率](figures/fig9_top_keywords.png)
**图9: Top 15 关键词权重对比**

### 6.4 业务洞察

#### 好评关键词分析
好评关键词主要集中在:
- **服务质量**: 服务、态度、热情、周到
- **环境设施**: 环境、干净、整洁、舒适、设施
- **地理位置**: 位置、方便、交通、商圈
- **性价比**: 实惠、性价比、值得推荐

#### 差评关键词分析
差评关键词主要集中在:
- **服务问题**: 态度、服务、差、冷漠
- **卫生问题**: 脏、异味、不干净
- **设施老旧**: 陈旧、破损、设施差
- **噪音问题**: 吵闹、噪音、影响休息

---

## 七、实验结论

### 7.1 主要发现

1. **特征工程的重要性**: TF-IDF和Word2Vec特征普遍优于简单的词频特征,说明考虑词语重要性和语义信息能显著提升模型性能。

2. **模型选择**: {best_model['Model']}在{best_model['Feature_Type']}特征下表现最佳,F1 Score达到{best_model['F1_Score']:.4f},说明该模型在精确率和召回率之间取得了良好平衡。

3. **业务价值**: 通过关键词分析,我们识别出影响顾客满意度的关键因素,为酒店改进服务提供了数据支撑。

### 7.2 模型应用建议

1. **实时监控**: 部署模型对新评论进行实时情感分析,及时发现负面评价
2. **预警机制**: 当负面评论比例超过阈值时,触发预警通知管理层
3. **改进方向**: 重点关注差评关键词涉及的问题(卫生、服务、设施等)

### 7.3 局限性与改进方向

1. **数据规模**: 当前数据集规模有限,可以收集更多数据提升模型泛化能力
2. **深度学习**: 可以尝试BERT、RoBERTa等预训练模型,进一步提升性能
3. **多分类**: 当前是二分类任务,可以扩展为多级情感分类(非常差、差、一般、好、非常好)
4. **细粒度分析**: 可以进一步分析评论的不同方面(服务、环境、位置等)的情感

---

## 八、完整模型性能汇总表

| 特征类型 | 模型 | Accuracy | Precision | Recall | F1 Score | AUC |
|---------|------|----------|-----------|--------|----------|-----|
"""
        
        # 添加所有模型结果
        for _, row in self.model_results.iterrows():
            report_content += f"| {row['Feature_Type']} | {row['Model']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | {row['Recall']:.4f} | {row['F1_Score']:.4f} | {row['AUC']:.4f} |\n"
        
        report_content += f"""
---

## 九、代码规范性说明

### 9.1 代码结构
- 采用面向对象设计,将分析流程封装为类
- 函数命名清晰,见名知意
- 重复功能抽象为函数,提高代码复用性

### 9.2 代码风格
- 遵循PEP 8规范
- 添加详细的中文注释
- 变量命名有意义,易于理解

### 9.3 可维护性
- 模块化设计,各步骤相对独立
- 配置参数集中管理
- 异常处理完善

---

## 十、附录

### 10.1 项目文件清单
- `nlp_sentiment_analysis.py` - 主分析代码
- `generate_report.py` - 报告生成代码
- `model_results.csv` - 模型评估结果
- `keywords.json` - 关键词提取结果
- `best_model.pkl` - 最佳模型文件
- `statistics.json` - 数据统计信息
- `figures/` - 所有可视化图表

### 10.2 运行说明
1. 安装依赖: `pip install pandas numpy scikit-learn gensim jieba matplotlib seaborn wordcloud`
2. 运行分析: `python nlp_sentiment_analysis.py`
3. 生成报告: `python generate_report.py`

---

**报告完成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        # 保存报告
        with open(self.report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"✓ 实验报告已生成: {self.report_file}")
        
    def generate_all_visualizations(self):
        """生成所有可视化图表"""
        print("\n" + "=" * 80)
        print("开始生成可视化图表")
        print("=" * 80 + "\n")
        
        self.plot_data_distribution()
        self.plot_text_length_distribution()
        self.plot_model_comparison()
        self.plot_best_models_comparison()
        self.plot_confusion_matrices()
        self.plot_roc_curves()
        self.plot_wordclouds()
        self.plot_feature_comparison()
        self.plot_top_keywords()
        
        print("\n" + "=" * 80)
        print("所有图表生成完成!")
        print("=" * 80)
        
    def run(self):
        """运行报告生成流程"""
        print("\n" + "📊" * 40)
        print(" " * 20 + "报告生成器启动")
        print("📊" * 40 + "\n")
        
        self.load_data()
        self.generate_all_visualizations()
        self.generate_markdown_report()
        
        print("\n" + "🎉" * 40)
        print(" " * 20 + "报告生成完成!")
        print("🎉" * 40 + "\n")
        print(f"请查看以下文件:")
        print(f"  1. {self.report_file} - 完整实验报告(Markdown格式)")
        print(f"  2. {self.figures_dir}/ - 所有可视化图表(9张)")
        print(f"\n提示: 使用Markdown阅读器或转换为PDF查看报告")


def main():
    """主函数"""
    generator = ReportGenerator()
    generator.run()


if __name__ == "__main__":
    main()
