import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import seaborn as sns
from scipy import stats

# 载入数据
file_path = r"C:\Users\cathy\Desktop\air_data[dataset 2].csv"
data = pd.read_csv(file_path)

# 转换日期列为datetime格式
data['FFP_DATE'] = pd.to_datetime(data['FFP_DATE'], errors='coerce')
data['LAST_FLIGHT_DATE'] = pd.to_datetime(data['LAST_FLIGHT_DATE'], errors='coerce')
data['LOAD_TIME'] = pd.to_datetime(data['LOAD_TIME'], errors='coerce')

# 1. 数据清洗（缺失值处理）
print("缺失值检查：")
print(data.isnull().sum())  # 打印每列的缺失值数量

# 填补缺失值
data['AGE'] = data['AGE'].fillna(data['AGE'].median())  # 使用中位数填补AGE

# 检查是否存在 'Monetary' 列
if 'Monetary' not in data.columns:
    print("‘Monetary’ 列不存在，使用‘SEG_KM_SUM’列代替。")
    data['Monetary'] = data['SEG_KM_SUM']  # 使用 'SEG_KM_SUM' 作为Monetary

# 检查是否存在 'Frequency' 列
if 'Frequency' not in data.columns:
    print("‘Frequency’ 列不存在，使用‘FLIGHT_COUNT’列代替。")
    data['Frequency'] = data['FLIGHT_COUNT']  # 使用 'FLIGHT_COUNT' 作为飞行频次列

# 检查是否存在 'Loyalty' 列
if 'Loyalty' not in data.columns:
    print("‘Loyalty’ 列不存在，使用计算得到的值代替。")
    if 'FFP_DATE' in data.columns and 'LOAD_TIME' in data.columns:
        data['Loyalty'] = ((data['LOAD_TIME'] - data['FFP_DATE']).dt.days) // 30
    else:
        print("缺失必要的日期列: 'FFP_DATE' 或 'LOAD_TIME'")

# 检查是否存在 'Customer_Value' 列
if 'Customer_Value' not in data.columns:
    print("‘Customer_Value’ 列不存在，使用计算得到的值代替。")
    if 'BP_SUM' in data.columns and 'EP_SUM_YR_1' in data.columns and 'EP_SUM_YR_2' in data.columns:
        data['Customer_Value'] = (data['BP_SUM'] + data['EP_SUM_YR_1'] + data['EP_SUM_YR_2']) / 3
    else:
        print("缺失必要的列: 'BP_SUM', 'EP_SUM_YR_1' 或 'EP_SUM_YR_2'")

# 填补缺失值
data['Frequency'] = data['Frequency'].fillna(data['Frequency'].median())
data['Loyalty'] = data['Loyalty'].fillna(data['Loyalty'].median())
data['Customer_Value'] = data['Customer_Value'].fillna(data['Customer_Value'].median())

# 对于分类列，使用最频繁值填补
data['GENDER'] = data['GENDER'].fillna(data['GENDER'].mode()[0])
data['WORK_CITY'] = data['WORK_CITY'].fillna(data['WORK_CITY'].mode()[0])
data['WORK_PROVINCE'] = data['WORK_PROVINCE'].fillna(data['WORK_PROVINCE'].mode()[0])
data['WORK_COUNTRY'] = data['WORK_COUNTRY'].fillna(data['WORK_COUNTRY'].mode()[0])

# 2. 计算 Recency 列
# 计算 Recency (最近一次飞行与当前时间的天数差)
if 'LAST_FLIGHT_DATE' in data.columns and 'LOAD_TIME' in data.columns:
    print("正在计算 Recency 列...")
    data['Recency'] = ((data['LOAD_TIME'] - data['LAST_FLIGHT_DATE']).dt.days)
    data['Recency'] = data['Recency'].clip(lower=0)
else:
    print("缺失必要的日期列: 'LAST_FLIGHT_DATE' 或 'LOAD_TIME'")

# 如果 Recency 列仍然包含 NaN，填充为 0
data['Recency'] = data['Recency'].fillna(0)

# 3. 离群点检测与去除 (Z-score方法)
z_scores = np.abs(stats.zscore(data[['Recency', 'Frequency', 'Monetary', 'Loyalty', 'Customer_Value']]))

data_cleaned = data[(z_scores < 3).all(axis=1)]  # 去除所有Z-score > 3的行

print(f"数据去除离群点后的样本数: {data_cleaned.shape[0]}")

# 转换日期列为datetime格式
data['FFP_DATE'] = pd.to_datetime(data['FFP_DATE'], errors='coerce')
data['LAST_FLIGHT_DATE'] = pd.to_datetime(data['LAST_FLIGHT_DATE'], errors='coerce')
data['LOAD_TIME'] = pd.to_datetime(data['LOAD_TIME'], errors='coerce')
# 4. 数据标准化
lrfmc_features = data_cleaned[['Recency', 'Frequency', 'Monetary', 'Loyalty', 'Customer_Value']]
scaler = StandardScaler()
lrfmc_scaled = scaler.fit_transform(lrfmc_features)

# 5. KMeans 聚类
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)  
data_cleaned['Cluster'] = kmeans.fit_predict(lrfmc_scaled)

# 6. 相关性分析
correlation_columns = [
    'LOAD_TIME',  # 入会时间
    'FFP_TIER',   # 会员卡级别
    'AGE',         # 客户年龄
    'FLIGHT_COUNT', # 飞行次数
    'SEG_KM_SUM',   # 总飞行公里数
    'LAST_TO_END',  # 最近一次乘机至结束时长
    'EXCHANGE_COUNT', # 积分兑换次数
    'EP_SUM'        # 总累计积分
]

data_selected = data_cleaned[correlation_columns]

# 计算相关系数矩阵
corr_matrix = data_selected.corr()

# 输出相关系数矩阵
print("相关系数矩阵：")
print(corr_matrix)

# 可视化相关系数矩阵的热力图
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap of Customer Attributes', fontsize=16)
plt.show()

# 7. 客户类别特征分析
cluster_summary = data_cleaned.groupby('Cluster').agg({
    'Recency': 'mean',
    'Frequency': 'mean',
    'Monetary': 'mean',
    'Loyalty': 'mean',
    'Customer_Value': 'mean',
    'AGE': 'mean',
    'GENDER': lambda x: x.mode()[0],  # 返回每个群体中最常见的性别
    'WORK_CITY': lambda x: x.mode()[0]  # 返回每个群体中最常见的工作城市
}).reset_index()

# 输出前几行分析结果
print(cluster_summary)

# 8. 聚类结果可视化
pca = PCA(n_components=2)
pca_result = pca.fit_transform(lrfmc_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(pca_result[:, 0], pca_result[:, 1], c=data_cleaned['Cluster'], cmap='viridis', marker='o', s=50, alpha=0.7)
plt.colorbar()
plt.title("PCA of Customer Segments")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.show()

# 9. 箱线图比较客户群体
plt.figure(figsize=(12, 6))

# Recency
plt.subplot(1, 3, 1)
sns.boxplot(x='Cluster', y='Recency', data=data_cleaned)
plt.title('Recency by Cluster')

# Frequency
plt.subplot(1, 3, 2)
sns.boxplot(x='Cluster', y='Frequency', data=data_cleaned)
plt.title('Frequency by Cluster')

# Monetary
plt.subplot(1, 3, 3)
sns.boxplot(x='Cluster', y='Monetary', data=data_cleaned)
plt.title('Monetary by Cluster')

plt.tight_layout()
plt.show()

# 10. 雷达图可视化
cluster_avg_values = data_cleaned.groupby('Cluster')[['Recency', 'Frequency', 'Monetary', 'Loyalty', 'Customer_Value']].mean()

# 标准化每个聚类的特征值
scaler = StandardScaler()
cluster_avg_scaled = scaler.fit_transform(cluster_avg_values)

# 为雷达图准备数据
categories = ['Recency', 'Frequency', 'Monetary', 'Loyalty', 'Customer_Value']
num_vars = len(categories)

# 创建雷达图
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

# 遍历每个聚类，绘制雷达图
for i in range(len(cluster_avg_scaled)):
    values = cluster_avg_scaled[i]
    values = np.concatenate((values, [values[0]]))  # 将最后一个值与第一个值连接，闭合图形
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()  # 计算每个特征的角度
    angles += angles[:1]  # 确保雷达图闭合

    ax.plot(angles, values, linewidth=2, label=f'Cluster {i+1}')
    ax.fill(angles, values, alpha=0.25)

# 设置雷达图标签
ax.set_yticklabels([])  # 不显示半径上的刻度
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=12)

# 添加图例
plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))

# 设置标题
plt.title('Radar Plot of Customer Segments', size=15, fontweight='bold')

# 显示雷达图
plt.show()

# 处理入会时间，拿到年份并按时间排序绘制柱状图
data['membership_year'] = data['FFP_DATE'].dt.year 

# 按年份统计人数
membership_year_counts = data['membership_year'].value_counts().sort_index()

# 绘制柱状图
plt.figure(figsize=(10, 6))
membership_year_counts.plot(kind='bar')
plt.title('Distribution of membership joining years')
plt.xlabel('years')
plt.ylabel('number of people')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 绘制会员性别比例饼图
gender_counts = data['GENDER'].value_counts()

plt.figure(figsize=(7, 7))
gender_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90, labels=['Male', 'Female'])
plt.title('Gender')
plt.ylabel('')  
plt.tight_layout()
plt.show()


# 绘制会员各级别人数条形图
level_counts = data['FFP_TIER'].value_counts()

plt.figure(figsize=(10, 6))
level_counts.plot(kind='bar')
plt.title('Member Bar')
plt.xlabel('bar')
plt.ylabel('number of people')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 绘制年龄分布图
plt.figure(figsize=(10, 6))
plt.hist(data['AGE'], bins=20, edgecolor='black')
plt.title('Member Age')
plt.xlabel('Age')
plt.ylabel('number of people')
plt.tight_layout()
plt.show()

# 绘制客户飞行次数箱线图
plt.figure(figsize=(10, 6))
plt.boxplot(data['FLIGHT_COUNT'])
plt.title('Flight Count')
plt.ylabel('n')
plt.tight_layout()
plt.show()

# 绘制客户总飞行公里数箱线图
plt.figure(figsize=(10, 6))
plt.boxplot(data['SEG_KM_SUM'])
plt.title ('Distribution of customers total flight kilometers')
plt.ylabel('Total flight kilometers')
plt.tight_layout()
plt.show()

