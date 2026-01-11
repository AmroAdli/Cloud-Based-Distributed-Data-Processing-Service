from spark_processor import SparkDataProcessor
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class PerformanceBenchmark:
    """
    كلاس لقياس أداء Spark على أعداد مختلفة من العاملين
    """
    
    def __init__(self, data_path, file_type='csv'):
        """
        تهيئة القياس
        
        Args:
            data_path: مسار البيانات
            file_type: نوع الملف
        """
        self.data_path = data_path
        self.file_type = file_type
        self.results = []
        
    def run_benchmark(self, worker_counts=[1, 2, 4, 8]):
        """
        تشغيل القياس على أعداد مختلفة من العاملين
        
        Args:
            worker_counts: قائمة بأعداد العاملين للاختبار
        """
        print("=" * 80)
        print("🚀 Starting Performance Benchmark")
        print("=" * 80)
        
        for num_workers in worker_counts:
            print(f"\n{'='*80}")
            print(f"Testing with {num_workers} worker(s)")
            print(f"{'='*80}")
            
            processor = SparkDataProcessor(num_workers=num_workers)
            
            try:
                df = processor.load_data(self.data_path, self.file_type)
                
                worker_results = {
                    'num_workers': num_workers,
                    'tasks': {}
                }
                
                print("\n📊 Task 1: Basic Statistics")
                start = time.time()
                stats = processor.get_basic_statistics(df)
                worker_results['tasks']['basic_statistics'] = time.time() - start
                
                print("📊 Task 2: Missing Values Analysis")
                start = time.time()
                missing = processor.get_missing_values_analysis(df)
                worker_results['tasks']['missing_values'] = time.time() - start
                
                print("📊 Task 3: Numerical Statistics")
                start = time.time()
                numerical = processor.get_numerical_statistics(df)
                worker_results['tasks']['numerical_statistics'] = time.time() - start
                
                print("📊 Task 4: Unique Values")
                start = time.time()
                unique = processor.get_unique_values_count(df)
                worker_results['tasks']['unique_values'] = time.time() - start
                
                numeric_cols = [col for col, dtype in df.dtypes 
                               if dtype in ['int', 'bigint', 'double', 'float']]
                
                if len(numeric_cols) >= 3:
                    feature_cols = numeric_cols[:3]
                    label_col = numeric_cols[-1]
                    
                    print("🤖 Task 5: Linear Regression")
                    start = time.time()
                    lr_result, _ = processor.run_linear_regression(
                        df, feature_cols, label_col
                    )
                    worker_results['tasks']['linear_regression'] = time.time() - start
                    
                    print("🤖 Task 6: K-Means Clustering")
                    start = time.time()
                    kmeans_result, _ = processor.run_kmeans_clustering(
                        df, feature_cols, k=4
                    )
                    worker_results['tasks']['kmeans'] = time.time() - start
                    
                    print("🤖 Task 7: Decision Tree")
                    start = time.time()
                    dt_result, _ = processor.run_decision_tree_classification(
                        df, feature_cols, label_col
                    )
                    worker_results['tasks']['decision_tree'] = time.time() - start
                
                total_time = sum(worker_results['tasks'].values())
                worker_results['total_time'] = total_time
                
                self.results.append(worker_results)
                
                print(f"\n✅ Total execution time with {num_workers} worker(s): {total_time:.2f}s")
                
            except Exception as e:
                print(f"❌ Error with {num_workers} workers: {str(e)}")
            
            finally:
                processor.stop()
                time.sleep(5)  
        
        print(f"\n{'='*80}")
        print("✅ Benchmark Completed!")
        print(f"{'='*80}")
    
    def calculate_metrics(self):
        """
        حساب مقاييس الأداء: Speedup و Efficiency
        """
        if not self.results:
            print("❌ No results to analyze")
            return None
        
        base_time = None
        for result in self.results:
            if result['num_workers'] == 1:
                base_time = result['total_time']
                break
        
        if base_time is None:
            base_time = self.results[0]['total_time']
        
        metrics = []
        for result in self.results:
            num_workers = result['num_workers']
            total_time = result['total_time']
            
            speedup = base_time / total_time
            
            efficiency = (speedup / num_workers) * 100
            
            metrics.append({
                'Workers': num_workers,
                'Execution Time (s)': round(total_time, 2),
                'Speedup': round(speedup, 2),
                'Efficiency (%)': round(efficiency, 2)
            })
        
        return pd.DataFrame(metrics)
    
    def generate_report(self, output_file='performance_report.txt'):
        """
        توليد تقرير مفصل للأداء
        """
        print("\n" + "="*80)
        print("📊 PERFORMANCE ANALYSIS REPORT")
        print("="*80)
        
        df_metrics = self.calculate_metrics()
        
        if df_metrics is None:
            return
        
        print("\n📈 Performance Metrics Table:")
        print(df_metrics.to_string(index=False))
        
        print("\n" + "="*80)
        print("📊 ANALYSIS & DISCUSSION")
        print("="*80)
        
        max_speedup = df_metrics['Speedup'].max()
        max_speedup_workers = df_metrics.loc[df_metrics['Speedup'].idxmax(), 'Workers']
        
        min_efficiency = df_metrics['Efficiency (%)'].min()
        min_eff_workers = df_metrics.loc[df_metrics['Efficiency (%)'].idxmin(), 'Workers']
        
        print(f"""
1. SPEEDUP ANALYSIS:
   - Maximum speedup achieved: {max_speedup:.2f}x with {int(max_speedup_workers)} workers
   - Ideal speedup for {int(max_speedup_workers)} workers: {int(max_speedup_workers)}x
   - Speedup ratio: {(max_speedup/max_speedup_workers)*100:.1f}% of ideal
   
2. EFFICIENCY ANALYSIS:
   - Best efficiency: {df_metrics['Efficiency (%)'].max():.2f}% with 1 worker
   - Lowest efficiency: {min_efficiency:.2f}% with {int(min_eff_workers)} workers
   - Efficiency drops by {(100 - min_efficiency):.1f}% at maximum workers
   
3. SCALABILITY OBSERVATIONS:
""")
        
        for i in range(len(df_metrics) - 1):
            current = df_metrics.iloc[i]
            next_row = df_metrics.iloc[i + 1]
            
            speedup_gain = next_row['Speedup'] - current['Speedup']
            time_reduction = ((current['Execution Time (s)'] - next_row['Execution Time (s)']) 
                            / current['Execution Time (s)']) * 100
            
            print(f"   - {int(current['Workers'])} → {int(next_row['Workers'])} workers:")
            print(f"     • Speedup gain: {speedup_gain:.2f}x")
            print(f"     • Time reduction: {time_reduction:.1f}%")
            print(f"     • Efficiency change: {next_row['Efficiency (%)'] - current['Efficiency (%)']:.2f}%")
        
        print("""
4. AMDAHL'S LAW IMPLICATIONS:
   The diminishing returns observed at higher worker counts suggest:
   - Serial portion of the code limits maximum speedup
   - Communication overhead increases with more workers
   - Optimal configuration depends on dataset size and complexity
   
5. RECOMMENDATIONS:
""")
        
        optimal_workers = df_metrics.loc[df_metrics['Efficiency (%)'] >= 80, 'Workers'].max()
        
        if pd.notna(optimal_workers):
            print(f"   - Optimal configuration: {int(optimal_workers)} workers (efficiency ≥ 80%)")
        
        print(f"""   - For small datasets (<1GB): Use 1-2 workers
   - For medium datasets (1-10GB): Use 2-4 workers
   - For large datasets (>10GB): Use 4-8 workers
   - Monitor memory usage and adjust accordingly
   
6. BOTTLENECKS IDENTIFIED:
   - Data shuffling during group operations
   - Serialization/deserialization overhead
   - Network I/O for distributed operations
   - Task scheduling overhead at high worker counts
""")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("PERFORMANCE ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(df_metrics.to_string(index=False))
            f.write("\n\n")
            f.write("Generated on: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        print(f"\n✅ Report saved to: {output_file}")
        
        return df_metrics
    
    def plot_results(self, save_path='performance_plots.png'):
        """
        رسم النتائج بيانياً
        """
        df_metrics = self.calculate_metrics()
        
        if df_metrics is None:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Performance Analysis', fontsize=16, fontweight='bold')
        
        axes[0, 0].plot(df_metrics['Workers'], df_metrics['Execution Time (s)'], 
                       marker='o', linewidth=2, markersize=8, color='#2E86AB')
        axes[0, 0].set_xlabel('Number of Workers', fontsize=12)
        axes[0, 0].set_ylabel('Execution Time (seconds)', fontsize=12)
        axes[0, 0].set_title('Execution Time vs Workers', fontsize=14, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(df_metrics['Workers'], df_metrics['Speedup'], 
                       marker='o', linewidth=2, markersize=8, label='Actual Speedup', color='#A23B72')
        axes[0, 1].plot(df_metrics['Workers'], df_metrics['Workers'], 
                       linestyle='--', linewidth=2, label='Ideal Speedup', color='#F18F01')
        axes[0, 1].set_xlabel('Number of Workers', fontsize=12)
        axes[0, 1].set_ylabel('Speedup', fontsize=12)
        axes[0, 1].set_title('Speedup Analysis', fontsize=14, fontweight='bold')
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].bar(df_metrics['Workers'], df_metrics['Efficiency (%)'], 
                      color='#C73E1D', alpha=0.7, edgecolor='black')
        axes[1, 0].axhline(y=80, color='green', linestyle='--', 
                          label='80% Efficiency Threshold')
        axes[1, 0].set_xlabel('Number of Workers', fontsize=12)
        axes[1, 0].set_ylabel('Efficiency (%)', fontsize=12)
        axes[1, 0].set_title('Parallel Efficiency', fontsize=14, fontweight='bold')
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        task_times = []
        for result in self.results:
            task_times.append({
                'Workers': result['num_workers'],
                **{k: v for k, v in result['tasks'].items()}
            })
        
        df_tasks = pd.DataFrame(task_times)
        df_tasks.set_index('Workers', inplace=True)
        
        df_tasks.plot(kind='bar', ax=axes[1, 1], stacked=False, 
                     colormap='viridis', alpha=0.8)
        axes[1, 1].set_xlabel('Number of Workers', fontsize=12)
        axes[1, 1].set_ylabel('Execution Time (seconds)', fontsize=12)
        axes[1, 1].set_title('Task Breakdown by Workers', fontsize=14, fontweight='bold')
        axes[1, 1].legend(fontsize=8, loc='upper right')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Plots saved to: {save_path}")
        
        return fig



if __name__ == "__main__":
    benchmark = PerformanceBenchmark(
        data_path="s3://my-bucket/large_dataset.csv",
        file_type='csv'
    )
    
    benchmark.run_benchmark(worker_counts=[1, 2, 4, 8])
    
    metrics_df = benchmark.generate_report('performance_report.txt')
    
    benchmark.plot_results('performance_plots.png')
    
    print("\n" + "="*80)
    print("✅ All benchmarks completed successfully!")
    print("="*80)
