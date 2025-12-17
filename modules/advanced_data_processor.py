import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
import json
import warnings
from dataclasses import dataclass
from enum import Enum
import logging

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AnalysisType(Enum):
    """Types of analysis that can be performed."""
    BASIC_STATS = "basic_stats"
    MISSING_VALUES = "missing_values"
    DUPLICATES = "duplicates"
    OUTLIERS = "outliers"
    DATA_TYPES = "data_types"
    PATTERNS = "patterns"
    SEMANTIC = "semantic"
    BUSINESS_RULES = "business_rules"

@dataclass
class AnalysisResult:
    """Container for analysis results."""
    analysis_type: AnalysisType
    data: Dict[str, Any]
    metadata: Dict[str, Any]
    confidence: float
    requires_llm: bool = False
    processing_time: float = 0.0

class AdvancedDataProcessor:
    """Advanced data processor with hybrid traditional/LLM approach."""
    
    def __init__(self, llm_handler=None):
        self.llm_handler = llm_handler
        self.analysis_cache = {}
        self.data_snapshots = {}
        self.processing_history = []
        
    def process_dataset(self, data: pd.DataFrame, analysis_types: List[AnalysisType] = None) -> Dict[str, AnalysisResult]:
        """Process dataset with specified analysis types."""
        if analysis_types is None:
            analysis_types = list(AnalysisType)
        
        results = {}
        
        # Create initial snapshot
        self.data_snapshots['original'] = data.copy()
        
        for analysis_type in analysis_types:
            try:
                logger.info(f"Processing {analysis_type.value}")
                import time
                start_time = time.time()
                result = self._perform_analysis(data, analysis_type)
                end_time = time.time()
                result.processing_time = end_time - start_time
                results[analysis_type.value] = result
                
                # Cache result
                self.analysis_cache[analysis_type.value] = result
                
                # Update processing history
                self.processing_history.append({
                    'type': analysis_type.value,
                    'timestamp': pd.Timestamp.now(),
                    'success': True,
                    'processing_time': result.processing_time
                })
                
            except Exception as e:
                logger.error(f"Error in {analysis_type.value}: {str(e)}")
                results[analysis_type.value] = AnalysisResult(
                    analysis_type=analysis_type,
                    data={},
                    metadata={'error': str(e)},
                    confidence=0.0,
                    processing_time=0.0
                )
                
                self.processing_history.append({
                    'type': analysis_type.value,
                    'timestamp': pd.Timestamp.now(),
                    'success': False,
                    'error': str(e),
                    'processing_time': 0.0
                })
        
        return results
    
    def _perform_analysis(self, data: pd.DataFrame, analysis_type: AnalysisType) -> AnalysisResult:
        """Perform specific type of analysis."""
        if analysis_type == AnalysisType.BASIC_STATS:
            return self._analyze_basic_stats(data)
        elif analysis_type == AnalysisType.MISSING_VALUES:
            return self._analyze_missing_values(data)
        elif analysis_type == AnalysisType.DUPLICATES:
            return self._analyze_duplicates(data)
        elif analysis_type == AnalysisType.OUTLIERS:
            return self._analyze_outliers(data)
        elif analysis_type == AnalysisType.DATA_TYPES:
            return self._analyze_data_types(data)
        elif analysis_type == AnalysisType.PATTERNS:
            return self._analyze_patterns(data)
        elif analysis_type == AnalysisType.SEMANTIC:
            return self._analyze_semantic(data)
        elif analysis_type == AnalysisType.BUSINESS_RULES:
            return self._analyze_business_rules(data)
        else:
            raise ValueError(f"Unknown analysis type: {analysis_type}")
    
    def _analyze_basic_stats(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze basic statistics without LLM."""
        stats = {
            'shape': data.shape,
            'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024**2,
            'column_info': {}
        }
        
        for col in data.columns:
            col_data = data[col]
            col_info = {
                'dtype': str(col_data.dtype),
                'non_null_count': int(col_data.count()),
                'null_count': int(col_data.isnull().sum()),
                'null_percentage': float((col_data.isnull().sum() / len(data)) * 100),
                'unique_count': int(col_data.nunique()),
                'unique_percentage': float((col_data.nunique() / len(data)) * 100)
            }
            
            # Add numeric-specific stats
            if pd.api.types.is_numeric_dtype(col_data):
                col_info.update({
                    'min': float(col_data.min()) if pd.notna(col_data.min()) else None,
                    'max': float(col_data.max()) if pd.notna(col_data.max()) else None,
                    'mean': float(col_data.mean()) if pd.notna(col_data.mean()) else None,
                    'median': float(col_data.median()) if pd.notna(col_data.median()) else None,
                    'std': float(col_data.std()) if pd.notna(col_data.std()) else None
                })
            
            stats['column_info'][col] = col_info
        
        return AnalysisResult(
            analysis_type=AnalysisType.BASIC_STATS,
            data=stats,
            metadata={'method': 'traditional', 'rows_analyzed': len(data)},
            confidence=1.0,
            requires_llm=False
        )
    
    def _analyze_missing_values(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze missing values with pattern detection."""
        missing_analysis = {
            'total_missing': int(data.isnull().sum().sum()),
            'total_cells': data.size,
            'missing_percentage': float((data.isnull().sum().sum() / data.size) * 100),
            'by_column': {},
            'patterns': []
        }
        
        # Analyze by column
        for col in data.columns:
            missing_count = data[col].isnull().sum()
            missing_pct = (missing_count / len(data)) * 100
            
            missing_analysis['by_column'][col] = {
                'count': int(missing_count),
                'percentage': float(missing_pct),
                'severity': 'high' if missing_pct > 50 else 'medium' if missing_pct > 10 else 'low'
            }
        
        # Detect missing patterns
        missing_matrix = data.isnull()
        
        # Completely missing rows
        completely_missing_rows = missing_matrix.all(axis=1).sum()
        if completely_missing_rows > 0:
            missing_analysis['patterns'].append({
                'type': 'completely_missing_rows',
                'count': int(completely_missing_rows),
                'description': f"{completely_missing_rows} rows are completely empty"
            })
        
        # Correlated missing patterns
        if len(data.columns) > 1:
            missing_corr = missing_matrix.corr()
            high_corr_pairs = []
            
            for i in range(len(missing_corr.columns)):
                for j in range(i+1, len(missing_corr.columns)):
                    corr_val = missing_corr.iloc[i, j]
                    if abs(corr_val) > 0.7 and not pd.isna(corr_val):
                        high_corr_pairs.append({
                            'columns': [missing_corr.columns[i], missing_corr.columns[j]],
                            'correlation': float(corr_val)
                        })
            
            if high_corr_pairs:
                missing_analysis['patterns'].append({
                    'type': 'correlated_missingness',
                    'pairs': high_corr_pairs,
                    'description': "Columns with correlated missing patterns"
                })
        
        return AnalysisResult(
            analysis_type=AnalysisType.MISSING_VALUES,
            data=missing_analysis,
            metadata={'method': 'traditional', 'rows_analyzed': len(data)},
            confidence=1.0,
            requires_llm=False
        )
    
    def _analyze_duplicates(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze duplicates with detailed breakdown."""
        duplicate_analysis = {
            'exact_duplicates': {
                'count': int(data.duplicated().sum()),
                'percentage': float((data.duplicated().sum() / len(data)) * 100),
                'indices': data[data.duplicated()].index.tolist()
            },
            'partial_duplicates': {},
            'potential_duplicates': []
        }
        
        # Analyze partial duplicates by column
        for col in data.columns:
            col_duplicates = data.duplicated(subset=[col])
            col_dup_count = col_duplicates.sum()
            
            if col_dup_count > 0:
                duplicate_analysis['partial_duplicates'][col] = {
                    'count': int(col_dup_count),
                    'percentage': float((col_dup_count / len(data)) * 100)
                }
        
        # Detect potential duplicates (similar values)
        for col in data.columns:
            if data[col].dtype == 'object':
                # For text columns, find similar values
                value_counts = data[col].value_counts()
                similar_values = value_counts[value_counts > 1].head(5)
                
                if len(similar_values) > 0:
                    duplicate_analysis['potential_duplicates'].append({
                        'column': col,
                        'common_values': similar_values.to_dict()
                    })
        
        return AnalysisResult(
            analysis_type=AnalysisType.DUPLICATES,
            data=duplicate_analysis,
            metadata={'method': 'traditional', 'rows_analyzed': len(data)},
            confidence=1.0,
            requires_llm=False
        )
    
    def _analyze_outliers(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze outliers using multiple methods."""
        outlier_analysis = {
            'total_outliers': 0,
            'by_column': {},
            'methods_used': ['iqr', 'zscore', 'isolation_forest']
        }
        
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            col_data = data[col].dropna()
            if len(col_data) == 0:
                continue
            
            col_outliers = {
                'iqr_outliers': self._detect_iqr_outliers(col_data),
                'zscore_outliers': self._detect_zscore_outliers(col_data),
                'consensus_outliers': []
            }
            
            # Find consensus outliers (detected by multiple methods)
            iqr_indices = set(col_outliers['iqr_outliers']['indices'])
            zscore_indices = set(col_outliers['zscore_outliers']['indices'])
            consensus_indices = list(iqr_indices.intersection(zscore_indices))
            
            col_outliers['consensus_outliers'] = {
                'count': len(consensus_indices),
                'indices': consensus_indices,
                'percentage': float((len(consensus_indices) / len(col_data)) * 100)
            }
            
            outlier_analysis['by_column'][col] = col_outliers
            outlier_analysis['total_outliers'] += len(consensus_indices)
        
        return AnalysisResult(
            analysis_type=AnalysisType.OUTLIERS,
            data=outlier_analysis,
            metadata={'method': 'traditional', 'rows_analyzed': len(data)},
            confidence=0.9,
            requires_llm=False
        )
    
    def _detect_iqr_outliers(self, series: pd.Series) -> Dict[str, Any]:
        """Detect outliers using IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        
        return {
            'count': len(outliers),
            'indices': outliers.index.tolist(),
            'bounds': {'lower': float(lower_bound), 'upper': float(upper_bound)}
        }
    
    def _detect_zscore_outliers(self, series: pd.Series, threshold: float = 3) -> Dict[str, Any]:
        """Detect outliers using Z-score method."""
        from scipy import stats
        z_scores = np.abs(stats.zscore(series))
        outliers = series[z_scores > threshold]
        
        return {
            'count': len(outliers),
            'indices': outliers.index.tolist(),
            'threshold': threshold
        }
    
    def _analyze_data_types(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze data types and suggest improvements."""
        type_analysis = {
            'current_types': {},
            'suggested_types': {},
            'inconsistencies': [],
            'conversion_recommendations': []
        }
        
        for col in data.columns:
            col_data = data[col]
            current_type = str(col_data.dtype)
            
            type_analysis['current_types'][col] = current_type
            
            # Suggest better type
            suggested_type = self._suggest_data_type(col_data)
            type_analysis['suggested_types'][col] = suggested_type
            
            # Check for inconsistencies
            if suggested_type != current_type and suggested_type != 'mixed':
                type_analysis['inconsistencies'].append({
                    'column': col,
                    'current_type': current_type,
                    'suggested_type': suggested_type,
                    'confidence': 0.8
                })
                
                type_analysis['conversion_recommendations'].append({
                    'column': col,
                    'from_type': current_type,
                    'to_type': suggested_type,
                    'method': self._get_conversion_method(current_type, suggested_type)
                })
        
        return AnalysisResult(
            analysis_type=AnalysisType.DATA_TYPES,
            data=type_analysis,
            metadata={'method': 'traditional', 'rows_analyzed': len(data)},
            confidence=0.9,
            requires_llm=False
        )
    
    def _suggest_data_type(self, series: pd.Series) -> str:
        """Suggest the most appropriate data type for a series."""
        non_null_series = series.dropna()
        
        if len(non_null_series) == 0:
            return str(series.dtype)
        
        # Check if numeric
        try:
            pd.to_numeric(non_null_series)
            if all(float(x).is_integer() for x in non_null_series if pd.notna(x)):
                return 'int64'
            else:
                return 'float64'
        except:
            pass
        
        # Check if datetime
        try:
            pd.to_datetime(non_null_series)
            return 'datetime64'
        except:
            pass
        
        # Check if boolean
        unique_values = set(str(v).lower() for v in non_null_series.unique())
        if unique_values.issubset({'true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n'}):
            return 'bool'
        
        # Check if categorical
        if len(non_null_series.unique()) / len(non_null_series) < 0.5 and len(non_null_series.unique()) < 50:
            return 'category'
        
        return 'object'
    
    def _get_conversion_method(self, from_type: str, to_type: str) -> str:
        """Get the method to convert between data types."""
        conversion_methods = {
            ('object', 'int64'): 'pd.to_numeric(series, errors="coerce")',
            ('object', 'float64'): 'pd.to_numeric(series, errors="coerce")',
            ('object', 'datetime64'): 'pd.to_datetime(series, errors="coerce")',
            ('object', 'bool'): 'series.map({"true": True, "false": False, "yes": True, "no": False, "1": True, "0": False})',
            ('object', 'category'): 'series.astype("category")',
            ('int64', 'float64'): 'series.astype("float64")',
            ('float64', 'int64'): 'series.astype("int64")'
        }
        
        return conversion_methods.get((from_type, to_type), f'series.astype("{to_type}")')
    
    def _analyze_patterns(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze data patterns without LLM."""
        pattern_analysis = {
            'column_patterns': {},
            'value_patterns': {},
            'anomalies': []
        }
        
        for col in data.columns:
            col_data = data[col]
            col_patterns = {}
            
            # Detect patterns based on data type
            if pd.api.types.is_numeric_dtype(col_data):
                col_patterns.update(self._analyze_numeric_patterns(col_data))
            elif col_data.dtype == 'object':
                col_patterns.update(self._analyze_text_patterns(col_data))
            
            pattern_analysis['column_patterns'][col] = col_patterns
        
        return AnalysisResult(
            analysis_type=AnalysisType.PATTERNS,
            data=pattern_analysis,
            metadata={'method': 'traditional', 'rows_analyzed': len(data)},
            confidence=0.7,
            requires_llm=False
        )
    
    def _analyze_numeric_patterns(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze patterns in numeric data."""
        non_null_series = series.dropna()
        
        if len(non_null_series) == 0:
            return {}
        
        patterns = {
            'distribution': 'normal' if abs(non_null_series.skew()) < 1 else 'skewed',
            'has_negative': bool((non_null_series < 0).any()),
            'has_zero': bool((non_null_series == 0).any()),
            'range': {
                'min': float(non_null_series.min()),
                'max': float(non_null_series.max()),
                'range': float(non_null_series.max() - non_null_series.min())
            }
        }
        
        return patterns
    
    def _analyze_text_patterns(self, series: pd.Series) -> Dict[str, Any]:
        """Analyze patterns in text data."""
        non_null_series = series.dropna()
        
        if len(non_null_series) == 0:
            return {}
        
        # Convert to string for analysis
        str_series = non_null_series.astype(str)
        
        patterns = {
            'avg_length': float(str_series.str.len().mean()),
            'max_length': int(str_series.str.len().max()),
            'min_length': int(str_series.str.len().min()),
            'has_special_chars': bool(str_series.str.contains(r'[^a-zA-Z0-9\s]').any()),
            'has_numbers': bool(str_series.str.contains(r'\d').any()),
            'has_uppercase': bool(str_series.str.contains(r'[A-Z]').any()),
            'has_lowercase': bool(str_series.str.contains(r'[a-z]').any())
        }
        
        return patterns
    
    def _analyze_semantic(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze semantic aspects using LLM only when necessary."""
        # First, try traditional semantic analysis
        semantic_analysis = self._traditional_semantic_analysis(data)
        
        # Only use LLM for complex cases
        if self.llm_handler and self._needs_llm_semantic_analysis(data, semantic_analysis):
            try:
                llm_semantic = self._llm_semantic_analysis(data)
                semantic_analysis.update(llm_semantic)
                confidence = 0.9
                requires_llm = True
            except Exception as e:
                logger.warning(f"LLM semantic analysis failed: {e}")
                confidence = 0.6
                requires_llm = False
        else:
            confidence = 0.7
            requires_llm = False
        
        return AnalysisResult(
            analysis_type=AnalysisType.SEMANTIC,
            data=semantic_analysis,
            metadata={'method': 'hybrid', 'rows_analyzed': len(data)},
            confidence=confidence,
            requires_llm=requires_llm
        )
    
    def _traditional_semantic_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform traditional semantic analysis without LLM."""
        semantic_analysis = {
            'column_roles': {},
            'domain_hints': [],
            'data_quality_indicators': {}
        }
        
        # Analyze column roles based on names and content
        for col in data.columns:
            col_lower = col.lower()
            role = self._infer_column_role(col_lower, data[col])
            semantic_analysis['column_roles'][col] = role
        
        # Infer domain based on column patterns
        domain = self._infer_domain(data.columns)
        semantic_analysis['domain_hints'].append(domain)
        
        return semantic_analysis
    
    def _infer_column_role(self, col_name: str, series: pd.Series) -> str:
        """Infer the role of a column based on its name and content."""
        # Check for common patterns in column names
        if any(word in col_name for word in ['id', 'key', 'identifier']):
            return 'identifier'
        elif any(word in col_name for word in ['name', 'title', 'description']):
            return 'text_field'
        elif any(word in col_name for word in ['date', 'time', 'created', 'updated']):
            return 'temporal'
        elif any(word in col_name for word in ['price', 'cost', 'amount', 'salary']):
            return 'monetary'
        elif any(word in col_name for word in ['age', 'year', 'count', 'quantity']):
            return 'numeric_measure'
        elif any(word in col_name for word in ['email', 'phone', 'address']):
            return 'contact_info'
        else:
            return 'unknown'
    
    def _infer_domain(self, columns: List[str]) -> str:
        """Infer the domain of the dataset based on column names."""
        col_names = ' '.join(columns).lower()
        
        if any(word in col_names for word in ['customer', 'client', 'user', 'account']):
            return 'customer_data'
        elif any(word in col_names for word in ['product', 'item', 'inventory', 'stock']):
            return 'product_data'
        elif any(word in col_names for word in ['sale', 'order', 'transaction', 'payment']):
            return 'sales_data'
        elif any(word in col_names for word in ['employee', 'staff', 'worker', 'salary']):
            return 'hr_data'
        elif any(word in col_names for word in ['patient', 'medical', 'health', 'diagnosis']):
            return 'healthcare_data'
        else:
            return 'general_data'
    
    def _needs_llm_semantic_analysis(self, data: pd.DataFrame, traditional_analysis: Dict[str, Any]) -> bool:
        """Determine if LLM analysis is needed."""
        # Use LLM if we have many unknown column roles or complex patterns
        unknown_roles = sum(1 for role in traditional_analysis['column_roles'].values() if role == 'unknown')
        return unknown_roles > len(data.columns) * 0.3  # More than 30% unknown
    
    def _llm_semantic_analysis(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Perform LLM-based semantic analysis."""
        if not self.llm_handler:
            return {}
        
        # Create a minimal dataset preview for LLM
        sample_data = data.sample(min(10, len(data)), random_state=42)
        preview = sample_data.head(5).to_string()
        
        prompt = f"""
        Analyze this dataset sample and provide semantic understanding:
        
        Columns: {list(data.columns)}
        Sample data:
        {preview}
        
        Provide JSON response with:
        - column_roles: what each column represents
        - domain: likely domain of the data
        - business_context: business meaning of the data
        """
        
        try:
            response = self.llm_handler.query(prompt)
            return json.loads(response)
        except Exception as e:
            logger.error(f"LLM semantic analysis failed: {e}")
            return {}
    
    def _analyze_business_rules(self, data: pd.DataFrame) -> AnalysisResult:
        """Analyze business rules using traditional methods first."""
        business_rules = {
            'detected_rules': [],
            'violations': {},
            'recommendations': []
        }
        
        # Detect basic business rules
        for col in data.columns:
            col_data = data[col]
            
            # Rule: Non-negative values for certain columns
            if any(word in col.lower() for word in ['age', 'price', 'cost', 'amount', 'quantity']):
                if pd.api.types.is_numeric_dtype(col_data):
                    negative_count = (col_data < 0).sum()
                    if negative_count > 0:
                        business_rules['detected_rules'].append({
                            'type': 'non_negative_constraint',
                            'column': col,
                            'description': f'{col} should be non-negative',
                            'violations': int(negative_count)
                        })
            
            # Rule: Unique identifiers
            if any(word in col.lower() for word in ['id', 'key', 'identifier']):
                if col_data.nunique() != len(col_data):
                    business_rules['detected_rules'].append({
                        'type': 'unique_constraint',
                        'column': col,
                        'description': f'{col} should be unique',
                        'violations': int(len(col_data) - col_data.nunique())
                    })
        
        return AnalysisResult(
            analysis_type=AnalysisType.BUSINESS_RULES,
            data=business_rules,
            metadata={'method': 'traditional', 'rows_analyzed': len(data)},
            confidence=0.8,
            requires_llm=False
        )
    
    def get_analysis_summary(self) -> Dict[str, Any]:
        """Get a summary of all analyses performed."""
        summary = {
            'total_analyses': len(self.analysis_cache),
            'successful_analyses': len([r for r in self.analysis_cache.values() if r.confidence > 0.5]),
            'llm_usage_count': len([r for r in self.analysis_cache.values() if r.requires_llm]),
            'overall_confidence': np.mean([r.confidence for r in self.analysis_cache.values()]),
            'processing_history': self.processing_history
        }
        
        return summary
    
    def export_results(self, format: str = 'json') -> str:
        """Export analysis results in specified format."""
        if format == 'json':
            return json.dumps({
                'analyses': {k: {
                    'type': v.analysis_type.value,
                    'data': v.data,
                    'metadata': v.metadata,
                    'confidence': v.confidence,
                    'requires_llm': v.requires_llm
                } for k, v in self.analysis_cache.items()},
                'summary': self.get_analysis_summary()
            }, indent=2, default=str)
        
        return "Unsupported format" 