"""
中文酒店评论情感分析 - 完整NLP项目
数据集: ChnSentiCorp酒店评论数据
包含: 数据预处理、特征工程、模型训练、关键词提取、词云生成
"""

import pandas as pd
import numpy as np
import re
import jieba
import jieba.analyse
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, classification_report, confusion_matrix, roc_curve, auc)
from gensim.models import Word2Vec
from collections import Counter
import warnings
import pickle
import json
warnings.filterwarnings('ignore')

class ChineseNLPAnalysis:
    """中文NLP情感分析类"""
    
    def __init__(self, data_url):
        """初始化分析器"""
        self.data_url = data_url
        self.df = None
        self.stopwords = set()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        self.feature_names = {}
        
    def load_stopwords(self):
        """加载停用词表"""
        # 构建常用中文停用词
        stopwords_list = [
            '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', 
            '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有',
            '看', '好', '自己', '这', '那', '他', '她', '它', '们', '能', '与', '及',
            '个', '中', '大', '来', '为', '但', '而', '等', '之', '所', '以', '及',
            '对', '将', '从', '而', '且', '或', '但是', '如果', '只', '被', '向',
            '使', '由', '再', '还', '把', '让', '给', '比', '更', '最', '非常'
        ]
        self.stopwords = set(stopwords_list)
        print(f"已加载停用词: {len(self.stopwords)}个")
        
    def load_data(self):
        """加载数据集"""
        print("=" * 80)
        print("步骤1: 数据加载")
        print("=" * 80)
        
        try:
            self.df = pd.read_csv(self.data_url)
            print(f"✓ 成功加载数据: {self.df.shape[0]}条记录, {self.df.shape[1]}列")
            print(f"\n数据集列名: {list(self.df.columns)}")
            print(f"\n前3条数据预览:")
            print(self.df.head(3))
            print(f"\n数据集基本信息:")
            print(self.df.info())
            return True
        except Exception as e:
            print(f"✗ 数据加载失败: {e}")
            return False
    
    def preprocess_data(self):
        """数据预处理"""
        print("\n" + "=" * 80)
        print("步骤2: 数据预处理")
        print("=" * 80)
        
        # 删除缺失值
        original_size = len(self.df)
        self.df = self.df.dropna()
        print(f"✓ 删除缺失值: {original_size - len(self.df)}条")
        
        # 删除重复数据
        duplicate_count = self.df.duplicated().sum()
        self.df = self.df.drop_duplicates()
        print(f"✓ 删除重复数据: {duplicate_count}条")
        
        # 标准化列名
        self.df.columns = ['label', 'review']
        
        # 添加文本长度列
        self.df['text_length'] = self.df['review'].str.len()
        
        # 删除异常值(文本长度过短或过长)
        before_outlier = len(self.df)
        self.df = self.df[(self.df['text_length'] >= 10) & (self.df['text_length'] <= 1000)]
        print(f"✓ 删除异常文本长度数据: {before_outlier - len(self.df)}条")
        
        # 基础统计分析
        print(f"\n数据集统计信息:")
        print(f"  - 总样本数: {len(self.df)}")
        print(f"  - 正面评论: {(self.df['label'] == 1).sum()} ({(self.df['label'] == 1).sum() / len(self.df) * 100:.2f}%)")
        print(f"  - 负面评论: {(self.df['label'] == 0).sum()} ({(self.df['label'] == 0).sum() / len(self.df) * 100:.2f}%)")
        print(f"  - 平均文本长度: {self.df['text_length'].mean():.2f} 字符")
        print(f"  - 文本长度标准差: {self.df['text_length'].std():.2f}")
        
        # 加载停用词
        self.load_stopwords()
        
    def clean_text(self, text):
        """清洗文本"""
        # 去除特殊字符和数字
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z]', ' ', str(text))
        # 去除多余空格
        text = ' '.join(text.split())
        return text
    
    def tokenize_text(self, text):
        """中文分词并过滤停用词"""
        text = self.clean_text(text)
        words = jieba.cut(text)
        # 过滤停用词和单字
        words = [w for w in words if w not in self.stopwords and len(w) > 1]
        return ' '.join(words)
    
    def feature_engineering(self):
        """特征工程: CountVectorizer, TF-IDF, Word2Vec"""
        print("\n" + "=" * 80)
        print("步骤3: 特征工程")
        print("=" * 80)
        
        # 文本清洗和分词
        print("正在进行中文分词...")
        self.df['cleaned_review'] = self.df['review'].apply(self.tokenize_text)
        print("✓ 完成文本清洗和分词")
        
        # 划分训练集和测试集
        X = self.df['cleaned_review']
        y = self.df['label']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"✓ 数据集划分: 训练集 {len(self.X_train)}条, 测试集 {len(self.X_test)}条")
        
        # 1. CountVectorizer特征
        print("\n1. 提取CountVectorizer特征...")
        count_vectorizer = CountVectorizer(max_features=3000, min_df=5, max_df=0.7)
        X_train_count = count_vectorizer.fit_transform(self.X_train)
        X_test_count = count_vectorizer.transform(self.X_test)
        self.feature_names['count'] = count_vectorizer.get_feature_names_out()
        print(f"   特征维度: {X_train_count.shape[1]}")
        
        # 2. TF-IDF特征
        print("2. 提取TF-IDF特征...")
        tfidf_vectorizer = TfidfVectorizer(max_features=3000, min_df=5, max_df=0.7)
        X_train_tfidf = tfidf_vectorizer.fit_transform(self.X_train)
        X_test_tfidf = tfidf_vectorizer.transform(self.X_test)
        self.feature_names['tfidf'] = tfidf_vectorizer.get_feature_names_out()
        print(f"   特征维度: {X_train_tfidf.shape[1]}")
        
        # 3. Word2Vec特征
        print("3. 训练Word2Vec模型...")
        sentences = [text.split() for text in self.X_train]
        w2v_model = Word2Vec(sentences, vector_size=100, window=5, min_count=3, 
                            workers=4, epochs=10, seed=42)
        print(f"   词向量维度: {w2v_model.wv.vector_size}")
        print(f"   词汇表大小: {len(w2v_model.wv)}")
        
        # 将文本转换为Word2Vec特征(取平均)
        def text_to_w2v(text, model):
            words = text.split()
            word_vectors = [model.wv[word] for word in words if word in model.wv]
            if len(word_vectors) > 0:
                return np.mean(word_vectors, axis=0)
            else:
                return np.zeros(model.wv.vector_size)
        
        X_train_w2v = np.array([text_to_w2v(text, w2v_model) for text in self.X_train])
        X_test_w2v = np.array([text_to_w2v(text, w2v_model) for text in self.X_test])
        
        # 保存特征
        self.features = {
            'count': (X_train_count, X_test_count, count_vectorizer),
            'tfidf': (X_train_tfidf, X_test_tfidf, tfidf_vectorizer),
            'word2vec': (X_train_w2v, X_test_w2v, w2v_model)
        }
        
        print("✓ 特征工程完成")
        
    def train_models(self):
        """训练多个模型并比较效果"""
        print("\n" + "=" * 80)
        print("步骤4: 模型训练与评估")
        print("=" * 80)
        
        # 定义多个模型
        models_config = {
            'Naive Bayes': MultinomialNB(alpha=0.1),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=1.0),
            'Linear SVM': LinearSVC(max_iter=2000, random_state=42, C=0.5),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=20),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5)
        }
        
        # 对每个特征类型训练所有模型
        for feature_name, (X_train, X_test, vectorizer) in self.features.items():
            print(f"\n使用 {feature_name.upper()} 特征训练模型:")
            print("-" * 80)
            
            for model_name, model in models_config.items():
                # 某些模型不支持稀疏矩阵或密集矩阵
                try:
                    # 训练模型
                    model.fit(X_train, self.y_train)
                    
                    # 预测
                    y_pred = model.predict(X_test)
                    y_pred_proba = None
                    if hasattr(model, 'predict_proba'):
                        y_pred_proba = model.predict_proba(X_test)[:, 1]
                    elif hasattr(model, 'decision_function'):
                        y_pred_proba = model.decision_function(X_test)
                    
                    # 计算评估指标
                    accuracy = accuracy_score(self.y_test, y_pred)
                    precision = precision_score(self.y_test, y_pred)
                    recall = recall_score(self.y_test, y_pred)
                    f1 = f1_score(self.y_test, y_pred)
                    
                    # 计算AUC
                    roc_auc = None
                    if y_pred_proba is not None:
                        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
                        roc_auc = auc(fpr, tpr)
                    
                    # 保存结果
                    key = f"{feature_name}_{model_name}"
                    self.results[key] = {
                        'model': model,
                        'feature_type': feature_name,
                        'model_name': model_name,
                        'accuracy': accuracy,
                        'precision': precision,
                        'recall': recall,
                        'f1': f1,
                        'auc': roc_auc,
                        'y_pred': y_pred,
                        'y_pred_proba': y_pred_proba,
                        'confusion_matrix': confusion_matrix(self.y_test, y_pred)
                    }
                    
                    # 打印结果
                    print(f"{model_name:25} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, "
                          f"Recall: {recall:.4f}, F1: {f1:.4f}", end='')
                    if roc_auc:
                        print(f", AUC: {roc_auc:.4f}")
                    else:
                        print()
                        
                except Exception as e:
                    print(f"{model_name:25} - 训练失败: {str(e)}")
        
        print("\n✓ 模型训练完成")
        
    def extract_keywords(self):
        """提取好评和差评的关键词"""
        print("\n" + "=" * 80)
        print("步骤5: 关键词提取")
        print("=" * 80)
        
        # 分离好评和差评
        positive_reviews = self.df[self.df['label'] == 1]['review'].tolist()
        negative_reviews = self.df[self.df['label'] == 0]['review'].tolist()
        
        # 合并文本
        positive_text = ' '.join(positive_reviews)
        negative_text = ' '.join(negative_reviews)
        
        # 使用jieba提取关键词
        print("提取好评关键词...")
        positive_keywords = jieba.analyse.extract_tags(positive_text, topK=50, withWeight=True)
        
        print("提取差评关键词...")
        negative_keywords = jieba.analyse.extract_tags(negative_text, topK=50, withWeight=True)
        
        # 保存关键词
        self.keywords = {
            'positive': positive_keywords,
            'negative': negative_keywords
        }
        
        print(f"✓ 好评关键词(Top 10):")
        for word, weight in positive_keywords[:10]:
            print(f"   {word}: {weight:.4f}")
        
        print(f"\n✓ 差评关键词(Top 10):")
        for word, weight in negative_keywords[:10]:
            print(f"   {word}: {weight:.4f}")
        
    def save_results(self):
        """保存分析结果"""
        print("\n" + "=" * 80)
        print("步骤6: 保存结果")
        print("=" * 80)
        
        # 保存模型评估结果
        results_df = []
        for key, result in self.results.items():
            results_df.append({
                'Feature_Type': result['feature_type'],
                'Model': result['model_name'],
                'Accuracy': result['accuracy'],
                'Precision': result['precision'],
                'Recall': result['recall'],
                'F1_Score': result['f1'],
                'AUC': result['auc'] if result['auc'] else 0
            })
        
        results_df = pd.DataFrame(results_df)
        results_df = results_df.sort_values('F1_Score', ascending=False)
        results_df.to_csv('model_results.csv', index=False, encoding='utf-8-sig')
        print("✓ 模型评估结果已保存到: model_results.csv")
        
        # 保存关键词
        keywords_data = {
            'positive_keywords': self.keywords['positive'],
            'negative_keywords': self.keywords['negative']
        }
        with open('keywords.json', 'w', encoding='utf-8') as f:
            json.dump(keywords_data, f, ensure_ascii=False, indent=2)
        print("✓ 关键词已保存到: keywords.json")
        
        # 保存最佳模型
        best_model_key = results_df.iloc[0]['Feature_Type'] + '_' + results_df.iloc[0]['Model']
        best_model = self.results[best_model_key]['model']
        with open('best_model.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        print(f"✓ 最佳模型已保存到: best_model.pkl")
        print(f"   最佳模型: {results_df.iloc[0]['Model']} ({results_df.iloc[0]['Feature_Type']})")
        print(f"   F1 Score: {results_df.iloc[0]['F1_Score']:.4f}")
        
        # 保存数据集统计信息
        statistics = {
            'total_samples': len(self.df),
            'positive_samples': int((self.df['label'] == 1).sum()),
            'negative_samples': int((self.df['label'] == 0).sum()),
            'avg_text_length': float(self.df['text_length'].mean()),
            'std_text_length': float(self.df['text_length'].std()),
            'train_samples': len(self.X_train),
            'test_samples': len(self.X_test)
        }
        with open('statistics.json', 'w', encoding='utf-8') as f:
            json.dump(statistics, f, ensure_ascii=False, indent=2)
        print("✓ 数据统计信息已保存到: statistics.json")
        
        # 保存完整的results对象供报告生成使用
        results_for_report = {}
        for key, result in self.results.items():
            results_for_report[key] = {
                'feature_type': result['feature_type'],
                'model_name': result['model_name'],
                'accuracy': float(result['accuracy']),
                'precision': float(result['precision']),
                'recall': float(result['recall']),
                'f1': float(result['f1']),
                'auc': float(result['auc']) if result['auc'] else None,
                'y_pred': result['y_pred'].tolist(),
                'y_pred_proba': result['y_pred_proba'].tolist() if result['y_pred_proba'] is not None else None,
                'confusion_matrix': result['confusion_matrix'].tolist()
            }
        
        with open('all_results.json', 'w', encoding='utf-8') as f:
            json.dump(results_for_report, f, ensure_ascii=False, indent=2)
        
        # 保存y_test用于报告生成
        np.save('y_test.npy', self.y_test.values)
        print("✓ 完整结果已保存到: all_results.json, y_test.npy")
        
    def run_full_pipeline(self):
        """运行完整的NLP分析流程"""
        print("\n" + "🚀" * 40)
        print(" " * 20 + "中文酒店评论情感分析")
        print("🚀" * 40 + "\n")
        
        # 执行各个步骤
        if not self.load_data():
            return
        
        self.preprocess_data()
        self.feature_engineering()
        self.train_models()
        self.extract_keywords()
        self.save_results()
        
        print("\n" + "🎉" * 40)
        print(" " * 20 + "分析流程完成!")
        print("🎉" * 40 + "\n")
        print("生成的文件:")
        print("  1. model_results.csv - 模型评估结果")
        print("  2. keywords.json - 好评/差评关键词")
        print("  3. best_model.pkl - 最佳模型")
        print("  4. statistics.json - 数据统计信息")
        print("  5. all_results.json - 完整结果(用于报告生成)")
        print("  6. y_test.npy - 测试集标签(用于报告生成)")
        print("\n请运行 generate_report.py 生成可视化报告")


def main():
    """主函数"""
    # 数据集URL
    data_url = "waimai_10k.csv"
    
    # 创建分析器实例
    analyzer = ChineseNLPAnalysis(data_url)
    
    # 运行完整流程
    analyzer.run_full_pipeline()


if __name__ == "__main__":
    main()
