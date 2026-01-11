from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.clustering import KMeans
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.fpm import FPGrowth
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator
import time
import json
from datetime import datetime

class SparkDataProcessor:
    """
    معالج البيانات باستخدام Apache Spark
    """
    
    def __init__(self, num_workers=1, app_name="CloudDataProcessing"):
        """
        تهيئة Spark Session
        
        Args:
            num_workers: عدد العاملين في الكلاستر
            app_name: اسم التطبيق
        """
        self.num_workers = num_workers
        self.spark = SparkSession.builder \
            .appName(app_name) \
            .config("spark.executor.instances", str(num_workers)) \
            .config("spark.executor.memory", "4g") \
            .config("spark.executor.cores", "2") \
            .config("spark.driver.memory", "2g") \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .getOrCreate()
        
        self.spark.sparkContext.setLogLevel("WARN")
        print(f"✅ Spark Session created with {num_workers} worker(s)")
    
    def load_data(self, file_path, file_type='csv'):
        """
        تحميل البيانات من التخزين السحابي
        
        Args:
            file_path: مسار الملف في S3
            file_type: نوع الملف (csv, json, parquet)
        
        Returns:
            DataFrame: البيانات المحملة
        """
        print(f"📂 Loading data from {file_path}...")
        start_time = time.time()
        
        if file_type == 'csv':
            df = self.spark.read.csv(file_path, header=True, inferSchema=True)
        elif file_type == 'json':
            df = self.spark.read.json(file_path)
        elif file_type == 'parquet':
            df = self.spark.read.parquet(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        load_time = time.time() - start_time
        print(f"✅ Data loaded in {load_time:.2f} seconds")
        
        return df
    
    
    def get_basic_statistics(self, df):
        """
        الإحصائية 1: معلومات أساسية عن البيانات
        """
        print("\n📊 Computing Basic Statistics...")
        start_time = time.time()
        
        stats = {
            'total_rows': df.count(),
            'total_columns': len(df.columns),
            'column_names': df.columns,
            'data_types': {col: str(dtype) for col, dtype in df.dtypes},
            'memory_size_mb': self._estimate_size(df),
            'computation_time': 0
        }
        
        stats['computation_time'] = time.time() - start_time
        print(f"✅ Basic statistics computed in {stats['computation_time']:.2f}s")
        
        return stats
    
    def get_missing_values_analysis(self, df):
        """
        الإحصائية 2: تحليل القيم المفقودة
        """
        print("\n🔍 Analyzing Missing Values...")
        start_time = time.time()
        
        total_count = df.count()
        missing_info = []
        
        for col in df.columns:
            null_count = df.filter(col_(col).isNull()).count()
            missing_pct = (null_count / total_count) * 100
            
            missing_info.append({
                'column': col,
                'missing_count': null_count,
                'missing_percentage': round(missing_pct, 2)
            })
        
        result = {
            'missing_values': missing_info,
            'total_rows': total_count,
            'computation_time': time.time() - start_time
        }
        
        print(f"✅ Missing values analyzed in {result['computation_time']:.2f}s")
        return result
    
    def get_numerical_statistics(self, df):
        """
        الإحصائية 3: إحصائيات للأعمدة الرقمية
        """
        print("\n📈 Computing Numerical Statistics...")
        start_time = time.time()
        
        numeric_cols = [col for col, dtype in df.dtypes 
                       if dtype in ['int', 'bigint', 'double', 'float']]
        
        if not numeric_cols:
            return {'error': 'No numerical columns found'}
        
        stats_df = df.select(numeric_cols).describe()
        
        stats_dict = {}
        for col in numeric_cols:
            col_stats = stats_df.select(col).collect()
            stats_dict[col] = {
                'count': float(col_stats[0][0]),
                'mean': float(col_stats[1][0]),
                'std': float(col_stats[2][0]),
                'min': float(col_stats[3][0]),
                'max': float(col_stats[4][0])
            }
        
        result = {
            'numerical_statistics': stats_dict,
            'computation_time': time.time() - start_time
        }
        
        print(f"✅ Numerical statistics computed in {result['computation_time']:.2f}s")
        return result
    
    def get_unique_values_count(self, df):
        """
        الإحصائية 4: عدد القيم الفريدة لكل عمود
        """
        print("\n🎯 Computing Unique Values Count...")
        start_time = time.time()
        
        unique_info = []
        
        for col in df.columns:
            distinct_count = df.select(col).distinct().count()
            
            most_common = df.groupBy(col).count() \
                           .orderBy(col_('count').desc()) \
                           .first()
            
            unique_info.append({
                'column': col,
                'unique_count': distinct_count,
                'most_frequent_value': str(most_common[0]) if most_common else None,
                'most_frequent_count': int(most_common[1]) if most_common else 0
            })
        
        result = {
            'unique_values_analysis': unique_info,
            'computation_time': time.time() - start_time
        }
        
        print(f"✅ Unique values counted in {result['computation_time']:.2f}s")
        return result
    
    
    def run_linear_regression(self, df, feature_cols, label_col):
        """
        ML Task 1: Linear Regression
        """
        print("\n🤖 Running Linear Regression...")
        start_time = time.time()
        
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        df_assembled = assembler.transform(df)
        
        train_df, test_df = df_assembled.randomSplit([0.8, 0.2], seed=42)
        
        lr = LinearRegression(featuresCol="features", labelCol=label_col)
        model = lr.fit(train_df)
        
        predictions = model.transform(test_df)
        
        evaluator = RegressionEvaluator(labelCol=label_col, predictionCol="prediction")
        rmse = evaluator.evaluate(predictions, {evaluator.metricName: "rmse"})
        r2 = evaluator.evaluate(predictions, {evaluator.metricName: "r2"})
        mae = evaluator.evaluate(predictions, {evaluator.metricName: "mae"})
        
        execution_time = time.time() - start_time
        
        result = {
            'model_type': 'Linear Regression',
            'metrics': {
                'RMSE': round(rmse, 4),
                'R2': round(r2, 4),
                'MAE': round(mae, 4)
            },
            'coefficients': [float(c) for c in model.coefficients],
            'intercept': float(model.intercept),
            'execution_time': round(execution_time, 2),
            'num_workers': self.num_workers,
            'train_samples': train_df.count(),
            'test_samples': test_df.count()
        }
        
        print(f"✅ Linear Regression completed in {execution_time:.2f}s")
        return result, predictions
    
    def run_kmeans_clustering(self, df, feature_cols, k=4):
        """
        ML Task 2: K-Means Clustering
        """
        print(f"\n🤖 Running K-Means Clustering (k={k})...")
        start_time = time.time()
        
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        df_assembled = assembler.transform(df)
        
        scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
        scaler_model = scaler.fit(df_assembled)
        df_scaled = scaler_model.transform(df_assembled)
        
        kmeans = KMeans(k=k, featuresCol="scaledFeatures", seed=42)
        model = kmeans.fit(df_scaled)
        
        predictions = model.transform(df_scaled)
        
        cluster_sizes = predictions.groupBy("prediction").count().collect()
        
        execution_time = time.time() - start_time
        
        result = {
            'model_type': 'K-Means Clustering',
            'k': k,
            'cluster_sizes': {row['prediction']: row['count'] for row in cluster_sizes},
            'centers': [center.tolist() for center in model.clusterCenters()],
            'inertia': float(model.summary.trainingCost),
            'execution_time': round(execution_time, 2),
            'num_workers': self.num_workers
        }
        
        print(f"✅ K-Means completed in {execution_time:.2f}s")
        return result, predictions
    
    def run_decision_tree_classification(self, df, feature_cols, label_col):
        """
        ML Task 3: Decision Tree Classification
        """
        print("\n🤖 Running Decision Tree Classification...")
        start_time = time.time()
        
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        df_assembled = assembler.transform(df)
        
        train_df, test_df = df_assembled.randomSplit([0.8, 0.2], seed=42)
        
        dt = DecisionTreeClassifier(featuresCol="features", labelCol=label_col)
        model = dt.fit(train_df)
        
        predictions = model.transform(test_df)
        
        evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col, predictionCol="prediction")
        
        accuracy = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})
        precision = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
        recall = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})
        f1 = evaluator.evaluate(predictions, {evaluator.metricName: "f1"})
        
        execution_time = time.time() - start_time
        
        result = {
            'model_type': 'Decision Tree Classification',
            'metrics': {
                'accuracy': round(accuracy, 4),
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'f1_score': round(f1, 4)
            },
            'tree_depth': model.depth,
            'num_nodes': model.numNodes,
            'execution_time': round(execution_time, 2),
            'num_workers': self.num_workers,
            'train_samples': train_df.count(),
            'test_samples': test_df.count()
        }
        
        print(f"✅ Decision Tree completed in {execution_time:.2f}s")
        return result, predictions
    
    def run_fp_growth(self, df, items_col, min_support=0.1, min_confidence=0.5):
        """
        ML Task 4: FP-Growth (Frequent Pattern Mining)
        """
        print("\n🤖 Running FP-Growth Algorithm...")
        start_time = time.time()
        
        fp_growth = FPGrowth(itemsCol=items_col, minSupport=min_support, 
                            minConfidence=min_confidence)
        model = fp_growth.fit(df)
        
        frequent_itemsets = model.freqItemsets.collect()
        association_rules = model.associationRules.collect()
        
        execution_time = time.time() - start_time
        
        result = {
            'model_type': 'FP-Growth',
            'min_support': min_support,
            'min_confidence': min_confidence,
            'frequent_itemsets_count': len(frequent_itemsets),
            'association_rules_count': len(association_rules),
            'top_itemsets': [
                {
                    'items': row['items'],
                    'freq': row['freq']
                } for row in frequent_itemsets[:10]
            ],
            'top_rules': [
                {
                    'antecedent': row['antecedent'],
                    'consequent': row['consequent'],
                    'confidence': float(row['confidence']),
                    'lift': float(row['lift']) if hasattr(row, 'lift') else None
                } for row in association_rules[:10]
            ],
            'execution_time': round(execution_time, 2),
            'num_workers': self.num_workers
        }
        
        print(f"✅ FP-Growth completed in {execution_time:.2f}s")
        return result
    
    
    def save_results(self, results, output_path):
        """
        حفظ النتائج في S3
        """
        print(f"\n💾 Saving results to {output_path}...")
        
        results_json = json.dumps(results, indent=2, default=str)
        
        with open(output_path, 'w') as f:
            f.write(results_json)
        
        print("✅ Results saved successfully")
    
    def _estimate_size(self, df):
        """
        تقدير حجم DataFrame بالميجابايت
        """
        num_rows = df.count()
        num_cols = len(df.columns)
        avg_size_per_cell = 8  
        
        total_bytes = num_rows * num_cols * avg_size_per_cell
        total_mb = total_bytes / (1024 * 1024)
        
        return round(total_mb, 2)
    
    def stop(self):
        """
        إيقاف Spark Session
        """
        self.spark.stop()
        print("🛑 Spark Session stopped")



if __name__ == "__main__":
    processor = SparkDataProcessor(num_workers=4)
    
    df = processor.load_data("s3://my-bucket/data.csv", file_type='csv')
    
    basic_stats = processor.get_basic_statistics(df)
    missing_analysis = processor.get_missing_values_analysis(df)
    numerical_stats = processor.get_numerical_statistics(df)
    unique_counts = processor.get_unique_values_count(df)
    
    feature_cols = ['feature1', 'feature2', 'feature3']
    
    lr_results, lr_predictions = processor.run_linear_regression(
        df, feature_cols, 'target'
    )
    
    kmeans_results, kmeans_predictions = processor.run_kmeans_clustering(
        df, feature_cols, k=4
    )
    
    dt_results, dt_predictions = processor.run_decision_tree_classification(
        df, feature_cols, 'label'
    )
    
    fp_results = processor.run_fp_growth(
        df, 'items', min_support=0.1, min_confidence=0.5
    )
    
    all_results = {
        'statistics': {
            'basic': basic_stats,
            'missing_values': missing_analysis,
            'numerical': numerical_stats,
            'unique_values': unique_counts
        },
        'ml_results': {
            'linear_regression': lr_results,
            'kmeans': kmeans_results,
            'decision_tree': dt_results,
            'fp_growth': fp_results
        }
    }
    
    processor.save_results(all_results, 's3://my-bucket/results.json')
    
    processor.stop()
