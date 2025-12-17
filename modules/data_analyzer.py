import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class DataAnalyzer:
    """Comprehensive data quality analyzer with traditional statistical methods."""
    
    def __init__(self):
        self.analysis_results = {}
    
    def analyze_data(self, data):
        """Perform comprehensive data quality analysis."""
        results = {
            'missing_values': self._analyze_missing_values(data),
            'duplicates': self._analyze_duplicates(data),
            'outliers': self._analyze_outliers(data),
            'data_types': self._analyze_data_types(data),
            'distributions': self._analyze_distributions(data),
            'correlations': self._analyze_correlations(data),
            'summary_stats': self._generate_summary_stats(data)
        }
        
        return results
    
    def _analyze_missing_values(self, data):
        """Analyze missing values patterns."""
        missing_info = {}
        total_missing = data.isnull().sum().sum()
        total_cells = data.size
        missing_percentage = (total_missing / total_cells) * 100
        
        by_column = {}
        for col in data.columns:
            missing_count = data[col].isnull().sum()
            missing_pct = (missing_count / len(data)) * 100
            by_column[col] = {
                'count': int(missing_count),
                'percentage': round(missing_pct, 2)
            }
        
        # Analyze missing patterns
        missing_patterns = self._identify_missing_patterns(data)
        
        return {
            'total_missing': int(total_missing),
            'missing_percentage': round(missing_percentage, 2),
            'by_column': by_column,
            'patterns': missing_patterns
        }
    
    def _identify_missing_patterns(self, data):
        """Identify patterns in missing data."""
        patterns = []
        
        # Check for columns with similar missing patterns
        missing_matrix = data.isnull()
        
        # Find completely missing rows
        completely_missing_rows = missing_matrix.all(axis=1).sum()
        if completely_missing_rows > 0:
            patterns.append({
                'type': 'completely_missing_rows',
                'count': int(completely_missing_rows),
                'description': f"{completely_missing_rows} rows are completely missing"
            })
        
        # Find columns with high correlation in missingness
        if len(data.columns) > 1:
            missing_corr = missing_matrix.corr()
            high_corr_pairs = []
            for i in range(len(missing_corr.columns)):
                for j in range(i+1, len(missing_corr.columns)):
                    corr_val = missing_corr.iloc[i, j]
                    if abs(corr_val) > 0.7 and not pd.isna(corr_val):
                        high_corr_pairs.append({
                            'columns': [missing_corr.columns[i], missing_corr.columns[j]],
                            'correlation': round(corr_val, 3)
                        })
            
            if high_corr_pairs:
                patterns.append({
                    'type': 'correlated_missingness',
                    'pairs': high_corr_pairs,
                    'description': "Columns with correlated missing patterns"
                })
        
        return patterns
    
    def _analyze_duplicates(self, data):
        """Analyze duplicate rows."""
        duplicate_rows = data.duplicated()
        duplicate_count = duplicate_rows.sum()
        duplicate_percentage = (duplicate_count / len(data)) * 100
        
        # Find duplicate indices
        duplicate_indices = data[duplicate_rows].index.tolist()
        
        # Analyze partial duplicates (same values in subset of columns)
        partial_duplicates = {}
        for col in data.columns:
            col_duplicates = data.duplicated(subset=[col])
            col_dup_count = col_duplicates.sum()
            if col_dup_count > 0:
                partial_duplicates[col] = {
                    'count': int(col_dup_count),
                    'percentage': round((col_dup_count / len(data)) * 100, 2)
                }
        
        return {
            'count': int(duplicate_count),
            'percentage': round(duplicate_percentage, 2),
            'indices': duplicate_indices,
            'partial_duplicates': partial_duplicates
        }
    
    def _analyze_outliers(self, data):
        """Analyze outliers using multiple methods."""
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        outlier_results = {}
        total_outliers = 0
        
        for col in numeric_columns:
            col_data = data[col].dropna()
            if len(col_data) == 0:
                continue
            
            outliers = self._detect_outliers_multiple_methods(col_data)
            outlier_results[col] = outliers
            total_outliers += outliers['count']
        
        return {
            'total_outliers': total_outliers,
            'by_column': outlier_results
        }
    
    def _detect_outliers_multiple_methods(self, series):
        """Detect outliers using multiple methods and return consensus."""
        outlier_methods = {}
        
        # IQR Method
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        iqr_outliers = series[(series < lower_bound) | (series > upper_bound)].index.tolist()
        outlier_methods['iqr'] = iqr_outliers
        
        # Z-Score Method
        z_scores = np.abs(stats.zscore(series))
        z_outliers = series[z_scores > 3].index.tolist()
        outlier_methods['zscore'] = z_outliers
        
        # Isolation Forest Method
        if len(series) > 10:
            try:
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                outlier_labels = iso_forest.fit_predict(series.values.reshape(-1, 1))
                iso_outliers = series[outlier_labels == -1].index.tolist()
                outlier_methods['isolation_forest'] = iso_outliers
            except:
                outlier_methods['isolation_forest'] = []
        
        # Consensus outliers (detected by at least 2 methods)
        all_outliers = set()
        for method_outliers in outlier_methods.values():
            all_outliers.update(method_outliers)
        
        consensus_outliers = []
        for outlier_idx in all_outliers:
            methods_detecting = sum(1 for method_outliers in outlier_methods.values() 
                                  if outlier_idx in method_outliers)
            if methods_detecting >= 2:
                consensus_outliers.append(outlier_idx)
        
        # Choose the most conservative method for reporting
        primary_method = 'iqr'
        primary_outliers = outlier_methods[primary_method]
        
        return {
            'count': len(primary_outliers),
            'indices': primary_outliers,
            'method': primary_method,
            'consensus_indices': consensus_outliers,
            'all_methods': outlier_methods
        }
    
    def _analyze_data_types(self, data):
        """Analyze data type consistency and suggest improvements."""
        type_analysis = {}
        inconsistencies = []
        
        for col in data.columns:
            col_data = data[col]
            current_dtype = str(col_data.dtype)
            
            # Analyze content to suggest better types
            suggested_type = self._suggest_data_type(col_data)
            
            type_analysis[col] = {
                'current_type': current_dtype,
                'suggested_type': suggested_type,
                'unique_values': int(col_data.nunique()),
                'null_values': int(col_data.isnull().sum())
            }
            
            # Check for inconsistencies
            if suggested_type != current_dtype and suggested_type != 'mixed':
                inconsistencies.append({
                    'column': col,
                    'current_type': current_dtype,
                    'suggested_type': suggested_type,
                    'issue': f"Column appears to be {suggested_type} but stored as {current_dtype}",
                    'suggestion': f"Consider converting to {suggested_type}"
                })
        
        return {
            'by_column': type_analysis,
            'inconsistencies': inconsistencies
        }
    
    def _suggest_data_type(self, series):
        """Suggest the most appropriate data type for a series."""
        # Remove null values for analysis
        non_null_series = series.dropna()
        
        if len(non_null_series) == 0:
            return str(series.dtype)
        
        # Check if all values can be converted to numeric
        try:
            pd.to_numeric(non_null_series)
            # Check if they're integers
            if all(float(x).is_integer() for x in non_null_series if pd.notna(x)):
                return 'int64'
            else:
                return 'float64'
        except:
            pass
        
        # Check if they're dates
        try:
            pd.to_datetime(non_null_series)
            return 'datetime64'
        except:
            pass
        
        # Check if they're booleans
        unique_values = set(str(v).lower() for v in non_null_series.unique())
        if unique_values.issubset({'true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n'}):
            return 'bool'
        
        # Check if categorical (low cardinality relative to size)
        if len(non_null_series.unique()) / len(non_null_series) < 0.5 and len(non_null_series.unique()) < 50:
            return 'category'
        
        return 'object'
    
    def _analyze_distributions(self, data):
        """Analyze the distributions of numeric columns."""
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        distributions = {}
        
        for col in numeric_columns:
            col_data = data[col].dropna()
            if len(col_data) == 0:
                continue
            
            distributions[col] = {
                'mean': float(col_data.mean()),
                'median': float(col_data.median()),
                'std': float(col_data.std()),
                'skewness': float(stats.skew(col_data)),
                'kurtosis': float(stats.kurtosis(col_data)),
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'range': float(col_data.max() - col_data.min())
            }
        
        return distributions
    
    def _analyze_correlations(self, data):
        """Analyze correlations between numeric columns."""
        numeric_data = data.select_dtypes(include=[np.number])
        
        if len(numeric_data.columns) < 2:
            return {}
        
        correlation_matrix = numeric_data.corr()
        
        # Find high correlations
        high_correlations = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = correlation_matrix.iloc[i, j]
                if abs(corr_val) > 0.7 and not pd.isna(corr_val):
                    high_correlations.append({
                        'column1': correlation_matrix.columns[i],
                        'column2': correlation_matrix.columns[j],
                        'correlation': round(corr_val, 3)
                    })
        
        return {
            'matrix': correlation_matrix.round(3).to_dict(),
            'high_correlations': high_correlations
        }
    
    def _generate_summary_stats(self, data):
        """Generate comprehensive summary statistics."""
        summary = {
            'total_rows': len(data),
            'total_columns': len(data.columns),
            'numeric_columns': len(data.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(data.select_dtypes(include=['object', 'category']).columns),
            'datetime_columns': len(data.select_dtypes(include=['datetime64']).columns),
            'total_missing_cells': int(data.isnull().sum().sum()),
            'missing_percentage': round((data.isnull().sum().sum() / data.size) * 100, 2),
            'memory_usage_mb': round(data.memory_usage(deep=True).sum() / 1024**2, 2)
        }
        
        return summary
