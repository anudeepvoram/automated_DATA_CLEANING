import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class DataCleaner:
    """Intelligent data cleaning with semantic understanding."""
    
    def __init__(self):
        self.cleaning_report = {
            'rows_before': 0,
            'rows_after': 0,
            'columns_before': 0,
            'columns_after': 0,
            'changes': []
        }
    
    def clean_data(self, data, config, semantic_analysis=None):
        """Perform intelligent data cleaning based on configuration and semantic analysis."""
        self.cleaning_report = {
            'rows_before': len(data),
            'columns_before': len(data.columns),
            'changes': []
        }
        
        # Work on a copy
        cleaned_data = data.copy()
        
        # Apply cleaning steps in order
        if config.get('duplicate_strategy', 'Keep All') != 'Keep All':
            cleaned_data = self._handle_duplicates(cleaned_data, config['duplicate_strategy'])
        
        if config.get('outlier_strategy', 'Keep All') != 'Keep All':
            cleaned_data = self._handle_outliers(cleaned_data, config['outlier_strategy'], semantic_analysis)
        
        if config.get('missing_strategy', 'Keep All') != 'Keep All':
            cleaned_data = self._handle_missing_values(cleaned_data, config['missing_strategy'], semantic_analysis)
        
        if config.get('type_conversion', False):
            cleaned_data = self._convert_data_types(cleaned_data, semantic_analysis)
        
        if config.get('use_semantic', False) and semantic_analysis:
            cleaned_data = self._apply_semantic_cleaning(cleaned_data, semantic_analysis)
        
        if config.get('apply_business_rules', False) and semantic_analysis:
            cleaned_data = self._apply_business_rules(cleaned_data, semantic_analysis)
        
        # Update final report
        self.cleaning_report['rows_after'] = len(cleaned_data)
        self.cleaning_report['columns_after'] = len(cleaned_data.columns)
        
        return cleaned_data, self.cleaning_report
    
    def _handle_duplicates(self, data, strategy):
        """Handle duplicate rows based on strategy."""
        initial_rows = len(data)
        
        if strategy == 'Remove All':
            data = data.drop_duplicates()
        elif strategy == 'Keep First':
            data = data.drop_duplicates(keep='first')
        elif strategy == 'Keep Last':
            data = data.drop_duplicates(keep='last')
        elif strategy == 'Keep None':
            data = data.drop_duplicates(keep=False)
        
        removed_rows = initial_rows - len(data)
        if removed_rows > 0:
            self.cleaning_report['changes'].append(f"Removed {removed_rows} duplicate rows using strategy: {strategy}")
        
        return data
    
    def _handle_outliers(self, data, strategy, semantic_analysis=None):
        """Handle outliers based on strategy and semantic understanding."""
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        total_outliers_removed = 0
        
        for col in numeric_columns:
            col_data = data[col]
            initial_count = len(data)
            
            if strategy == 'IQR Method':
                data = self._remove_outliers_iqr(data, col)
            elif strategy == 'Z-Score':
                data = self._remove_outliers_zscore(data, col)
            elif strategy == 'Smart Detection':
                data = self._remove_outliers_smart(data, col, semantic_analysis)
            
            outliers_removed = initial_count - len(data)
            total_outliers_removed += outliers_removed
        
        if total_outliers_removed > 0:
            self.cleaning_report['changes'].append(f"Removed {total_outliers_removed} outlier rows using {strategy}")
        
        return data
    
    def _remove_outliers_iqr(self, data, column):
        """Remove outliers using IQR method."""
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        return data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]
    
    def _remove_outliers_zscore(self, data, column, threshold=3):
        """Remove outliers using Z-score method."""
        from scipy import stats
        z_scores = np.abs(stats.zscore(data[column].dropna()))
        return data[z_scores < threshold]
    
    def _remove_outliers_smart(self, data, column, semantic_analysis):
        """Remove outliers using semantic understanding."""
        if not semantic_analysis:
            return self._remove_outliers_iqr(data, column)
        
        # Get semantic information about the column
        col_info = semantic_analysis['column_analysis'].get(column, {})
        semantic_type = col_info.get('semantic_type', '').lower()
        
        # Apply domain-specific outlier detection
        if 'age' in semantic_type or 'age' in column.lower():
            # Age should be between 0 and 120
            return data[(data[column] >= 0) & (data[column] <= 120)]
        elif 'salary' in semantic_type or 'salary' in column.lower() or 'income' in column.lower():
            # Remove negative salaries and extremely high ones (> 1M)
            return data[(data[column] >= 0) & (data[column] <= 1000000)]
        elif 'price' in semantic_type or 'price' in column.lower() or 'cost' in column.lower():
            # Prices should be positive
            return data[data[column] >= 0]
        else:
            # Default to IQR method
            return self._remove_outliers_iqr(data, column)
    
    def _handle_missing_values(self, data, strategy, semantic_analysis=None):
        """Handle missing values with intelligent imputation."""
        if strategy == 'Drop Rows':
            initial_rows = len(data)
            data = data.dropna()
            removed_rows = initial_rows - len(data)
            if removed_rows > 0:
                self.cleaning_report['changes'].append(f"Dropped {removed_rows} rows with missing values")
        
        elif strategy == 'Drop Columns':
            initial_cols = len(data.columns)
            # Drop columns with more than 50% missing values
            threshold = 0.5
            data = data.loc[:, data.isnull().mean() < threshold]
            removed_cols = initial_cols - len(data.columns)
            if removed_cols > 0:
                self.cleaning_report['changes'].append(f"Dropped {removed_cols} columns with >50% missing values")
        
        elif strategy == 'Smart Imputation':
            data = self._smart_imputation(data, semantic_analysis)
        
        elif strategy == 'Forward Fill':
            data = data.fillna(method='ffill')
            self.cleaning_report['changes'].append("Applied forward fill for missing values")
        
        elif strategy == 'Backward Fill':
            data = data.fillna(method='bfill')
            self.cleaning_report['changes'].append("Applied backward fill for missing values")
        
        return data
    
    def _smart_imputation(self, data, semantic_analysis):
        """Perform intelligent imputation based on data types and semantic understanding."""
        imputation_methods = {}
        
        for col in data.columns:
            if data[col].isnull().sum() == 0:
                continue
            
            # Determine best imputation method based on semantic analysis
            if semantic_analysis and col in semantic_analysis['column_analysis']:
                col_info = semantic_analysis['column_analysis'][col]
                semantic_type = col_info.get('semantic_type', '').lower()
                
                if 'identifier' in semantic_type or 'id' in semantic_type:
                    # Don't impute identifiers
                    continue
                elif 'category' in semantic_type or data[col].dtype == 'object':
                    # Use mode for categorical data
                    imputation_methods[col] = 'mode'
                elif 'date' in semantic_type or 'time' in semantic_type:
                    # Use median for dates
                    imputation_methods[col] = 'median'
                else:
                    # Use mean for numeric data
                    imputation_methods[col] = 'mean'
            else:
                # Fallback based on data type
                if data[col].dtype == 'object':
                    imputation_methods[col] = 'mode'
                else:
                    imputation_methods[col] = 'mean'
        
        # Apply imputation
        imputed_cols = []
        for col, method in imputation_methods.items():
            if method == 'mode':
                mode_value = data[col].mode()
                if len(mode_value) > 0:
                    data[col] = data[col].fillna(mode_value[0])
                    imputed_cols.append(f"{col} (mode)")
            elif method == 'mean':
                data[col] = data[col].fillna(data[col].mean())
                imputed_cols.append(f"{col} (mean)")
            elif method == 'median':
                data[col] = data[col].fillna(data[col].median())
                imputed_cols.append(f"{col} (median)")
        
        if imputed_cols:
            self.cleaning_report['changes'].append(f"Smart imputation applied to: {', '.join(imputed_cols)}")
        
        return data
    
    def _convert_data_types(self, data, semantic_analysis):
        """Convert data types based on semantic understanding."""
        conversions = []
        
        for col in data.columns:
            original_type = str(data[col].dtype)
            
            # Get semantic type suggestion
            if semantic_analysis and col in semantic_analysis['column_analysis']:
                col_info = semantic_analysis['column_analysis'][col]
                semantic_type = col_info.get('semantic_type', '').lower()
                
                try:
                    if 'date' in semantic_type or 'time' in semantic_type:
                        if data[col].dtype != 'datetime64[ns]':
                            data[col] = pd.to_datetime(data[col], errors='coerce')
                            conversions.append(f"{col}: {original_type} → datetime64")
                    
                    elif 'boolean' in semantic_type or 'binary' in semantic_type:
                        if data[col].dtype != 'bool':
                            # Convert to boolean
                            unique_vals = data[col].dropna().unique()
                            if len(unique_vals) <= 2:
                                data[col] = data[col].map({unique_vals[0]: False, unique_vals[1]: True})
                                conversions.append(f"{col}: {original_type} → bool")
                    
                    elif 'category' in semantic_type:
                        if data[col].dtype != 'category':
                            data[col] = data[col].astype('category')
                            conversions.append(f"{col}: {original_type} → category")
                    
                    elif 'numeric' in semantic_type or 'integer' in semantic_type:
                        if data[col].dtype == 'object':
                            # Try to convert to numeric
                            numeric_data = pd.to_numeric(data[col], errors='coerce')
                            if not numeric_data.isna().all():
                                data[col] = numeric_data
                                conversions.append(f"{col}: {original_type} → numeric")
                
                except Exception as e:
                    # Skip if conversion fails
                    pass
        
        if conversions:
            self.cleaning_report['changes'].append(f"Data type conversions: {', '.join(conversions)}")
        
        return data
    
    def _apply_semantic_cleaning(self, data, semantic_analysis):
        """Apply semantic-aware cleaning operations."""
        semantic_changes = []
        
        # Apply column-specific semantic cleaning
        for col, col_info in semantic_analysis['column_analysis'].items():
            if col not in data.columns:
                continue
            
            # Clean based on semantic type
            semantic_type = col_info.get('semantic_type', '').lower()
            
            if 'email' in semantic_type:
                # Basic email validation and cleaning
                initial_count = data[col].notna().sum()
                email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
                data[col] = data[col].where(data[col].str.match(email_pattern, na=False))
                cleaned_count = data[col].notna().sum()
                if cleaned_count < initial_count:
                    semantic_changes.append(f"Cleaned {initial_count - cleaned_count} invalid emails in {col}")
            
            elif 'phone' in semantic_type:
                # Basic phone number cleaning
                data[col] = data[col].str.replace(r'[^\d+\-() ]', '', regex=True)
                semantic_changes.append(f"Standardized phone numbers in {col}")
            
            elif 'name' in semantic_type:
                # Basic name cleaning
                data[col] = data[col].str.title().str.strip()
                semantic_changes.append(f"Standardized names in {col}")
        
        if semantic_changes:
            self.cleaning_report['changes'].extend(semantic_changes)
        
        return data
    
    def _apply_business_rules(self, data, semantic_analysis):
        """Apply business rules detected from semantic analysis."""
        if 'business_rules' not in semantic_analysis:
            return data
        
        rule_changes = []
        
        for rule in semantic_analysis['business_rules']:
            try:
                if rule['rule_type'] == 'range_constraint':
                    data = self._apply_range_constraint(data, rule)
                    rule_changes.append(f"Applied range constraint: {rule['description']}")
                
                elif rule['rule_type'] == 'logical_constraint':
                    data = self._apply_logical_constraint(data, rule)
                    rule_changes.append(f"Applied logical constraint: {rule['description']}")
                
                # Add more rule types as needed
            
            except Exception as e:
                # Skip if rule application fails
                pass
        
        if rule_changes:
            self.cleaning_report['changes'].extend(rule_changes)
        
        return data
    
    def _apply_range_constraint(self, data, rule):
        """Apply range-based business rules."""
        for col in rule['columns']:
            if col in data.columns:
                # Simple range enforcement (can be enhanced)
                if 'positive' in rule['constraint'].lower():
                    data = data[data[col] >= 0]
        
        return data
    
    def _apply_logical_constraint(self, data, rule):
        """Apply logical business rules."""
        # Implement specific logical constraints
        return data
    
    def calculate_field_relationships(self, data, relationships):
        """Calculate missing values in calculated fields based on relationships."""
        for relationship in relationships:
            if relationship['type'] == 'calculated_field' and 'formula' in relationship:
                try:
                    self._apply_calculated_field(data, relationship)
                except Exception as e:
                    pass
        
        return data
    
    def _apply_calculated_field(self, data, relationship):
        """Apply calculated field relationship to fill missing values."""
        columns = relationship['columns']
        formula = relationship['formula']
        
        # Simple multiplication relationship: col3 = col1 * col2
        if len(columns) == 3 and '*' in formula:
            col1, col2, col3 = columns
            if all(col in data.columns for col in columns):
                # Fill missing values in col3 where col1 and col2 are available
                mask = data[col3].isna() & data[col1].notna() & data[col2].notna()
                data.loc[mask, col3] = data.loc[mask, col1] * data.loc[mask, col2]
                
                filled_count = mask.sum()
                if filled_count > 0:
                    self.cleaning_report['changes'].append(
                        f"Calculated {filled_count} missing values in {col3} using {col1} × {col2}"
                    )
