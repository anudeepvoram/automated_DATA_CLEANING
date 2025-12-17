import pandas as pd
import numpy as np
import json
import os
from groq import Groq
from modules.calculator import Calculator
from datetime import datetime, date

def json_serializable(obj):
    """Convert non-serializable objects to JSON-serializable format."""
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif isinstance(obj, np.datetime64):
        return str(obj)
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif pd.isna(obj):
        return None
    return obj

try:
    import streamlit as st
    def _get_secret(key: str):
        try:
            return st.secrets.get(key)
        except Exception:
            return None
except Exception:
    def _get_secret(key: str):
        return None


class SemanticAnalyzer:
    """LLM-powered semantic analysis for understanding dataset context and domain."""
    
    def __init__(self):
        # Using Groq's open-source LLMs for cost-effective AI analysis
        groq_key = _get_secret("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") or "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"
        self.client = Groq(api_key=groq_key)
        self.calculator = Calculator()
    
    def analyze_dataset(self, data):
        """Perform comprehensive semantic analysis of the dataset."""
        # Prepare dataset summary for LLM
        dataset_summary = self._prepare_dataset_summary(data)
        
        # Get semantic analysis from LLM
        semantic_results = self._get_semantic_analysis(dataset_summary)
        
        # Analyze column relationships
        relationships = self._analyze_column_relationships(data, semantic_results)
        
        # Detect business rules
        business_rules = self._detect_business_rules(data, semantic_results)
        
        # Validate data against semantic expectations
        validation_results = self._validate_semantic_consistency(data, semantic_results)
        
        return {
            'dataset_context': semantic_results['dataset_context'],
            'column_analysis': semantic_results['column_analysis'],
            'relationships': relationships,
            'business_rules': business_rules,
            'validation_results': validation_results
        }
    
    def _prepare_dataset_summary(self, data):
        """Prepare a concise summary of the dataset for LLM analysis."""
        summary = {
            'shape': data.shape,
            'columns': {},
            'sample_data': {}
        }
        
        # Analyze each column
        for col in data.columns:
            col_info = {
                'dtype': str(data[col].dtype),
                'unique_count': int(data[col].nunique()),
                'null_count': int(data[col].isnull().sum()),
                'sample_values': []
            }
            
            # Get sample values (non-null)
            non_null_values = data[col].dropna()
            if len(non_null_values) > 0:
                sample_size = min(5, len(non_null_values))
                sample_values = non_null_values.head(sample_size)
                # Convert to JSON-serializable format
                col_info['sample_values'] = [json_serializable(val) for val in sample_values.tolist()]
            
            # Add basic statistics for numeric columns
            if data[col].dtype in ['int64', 'float64']:
                min_val = data[col].min()
                max_val = data[col].max()
                mean_val = data[col].mean()
                
                col_info['stats'] = {
                    'min': json_serializable(min_val) if pd.notna(min_val) else None,
                    'max': json_serializable(max_val) if pd.notna(max_val) else None,
                    'mean': json_serializable(mean_val) if pd.notna(mean_val) else None
                }
            
            summary['columns'][col] = col_info
        
        # Get a few sample rows and make them JSON-serializable
        sample_rows = data.head(3).copy()
        
        # Convert all values to JSON-serializable format
        for col in sample_rows.columns:
            sample_rows[col] = sample_rows[col].apply(json_serializable)
        
        summary['sample_data'] = sample_rows.to_dict('records')
        
        return summary
    
    def _get_semantic_analysis(self, dataset_summary):
        """Get semantic analysis from LLM."""
        prompt = f"""
        Analyze this dataset and provide semantic understanding. Here's the dataset summary:
        
        Dataset Shape: {dataset_summary['shape']}
        
        Columns Information:
        {json.dumps(dataset_summary['columns'], indent=2, default=json_serializable)}
        
        Sample Data:
        {json.dumps(dataset_summary['sample_data'], indent=2, default=json_serializable)}
        
        Please provide a JSON response with the following structure:
        {{
            "dataset_context": {{
                "domain": "e.g., e-commerce, healthcare, finance, etc.",
                "purpose": "What this dataset is likely used for",
                "description": "Brief description of the dataset"
            }},
            "column_analysis": {{
                "column_name": {{
                    "semantic_type": "e.g., identifier, measurement, category, currency, date, etc.",
                    "business_meaning": "What this column represents in business terms",
                    "expected_range": "Expected range or format of values",
                    "validation_rules": ["List of validation rules for this column"],
                    "anomalies": ["List of potential anomalies or issues detected"]
                }}
            }}
        }}
        
        Focus on:
        1. Understanding the business domain and context
        2. Identifying what each column represents semantically
        3. Detecting potential data quality issues based on business logic
        4. Suggesting validation rules based on domain knowledge
        5. Identifying unrealistic or impossible values (e.g., negative ages, future birth dates)
        """
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a data analyst expert who understands business domains and can provide semantic analysis of datasets. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            content = response.choices[0].message.content
            if content:
                return json.loads(content)
            else:
                return self._fallback_semantic_analysis(dataset_summary)
        
        except Exception as e:
            # Fallback analysis if LLM fails
            return self._fallback_semantic_analysis(dataset_summary)
    
    def _fallback_semantic_analysis(self, dataset_summary):
        """Provide basic semantic analysis if LLM is unavailable."""
        return {
            "dataset_context": {
                "domain": "Unknown",
                "purpose": "Data analysis",
                "description": "Dataset requiring cleaning and analysis"
            },
            "column_analysis": {
                col: {
                    "semantic_type": "unknown",
                    "business_meaning": f"Column {col}",
                    "expected_range": "To be determined",
                    "validation_rules": [],
                    "anomalies": []
                } for col in dataset_summary['columns'].keys()
            }
        }
    
    def _analyze_column_relationships(self, data, semantic_results):
        """Analyze relationships between columns using semantic understanding."""
        relationships = []
        
        # Use LLM to identify relationships
        relationship_prompt = f"""
        Based on the semantic analysis of this dataset, identify relationships between columns.
        
        Dataset Context: {semantic_results['dataset_context']}
        
        Column Analysis: {json.dumps(semantic_results['column_analysis'], indent=2)}
        
        Sample correlations and patterns from the actual data:
        {self._get_column_correlations(data)}
        
        Please identify relationships in JSON format:
        {{
            "relationships": [
                {{
                    "type": "calculated_field|parent_child|category_subcategory|temporal|business_rule",
                    "columns": ["col1", "col2", ...],
                    "description": "Description of the relationship",
                    "formula": "If it's a calculated field, provide the formula"
                }}
            ]
        }}
        """
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a data analyst who specializes in identifying column relationships in datasets."},
                    {"role": "user", "content": relationship_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            content = response.choices[0].message.content
            if content:
                result = json.loads(content)
                relationships = result.get('relationships', [])
            else:
                relationships = self._detect_simple_relationships(data)
        
        except Exception as e:
            # Fallback to simple correlation analysis
            relationships = self._detect_simple_relationships(data)
        
        return relationships
    
    def _get_column_correlations(self, data):
        """Get correlation information for numeric columns."""
        numeric_data = data.select_dtypes(include=[np.number])
        if len(numeric_data.columns) < 2:
            return "No numeric columns for correlation analysis"
        
        corr_matrix = numeric_data.corr()
        high_corr = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.7 and not pd.isna(corr_val):
                    high_corr.append({
                        'columns': [corr_matrix.columns[i], corr_matrix.columns[j]],
                        'correlation': round(corr_val, 3)
                    })
        
        return f"High correlations: {high_corr}"
    
    def _detect_simple_relationships(self, data):
        """Simple relationship detection without LLM."""
        relationships = []
        
        # Look for potential calculated fields
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) >= 3:
            for i, col1 in enumerate(numeric_cols):
                for j, col2 in enumerate(numeric_cols[i+1:], i+1):
                    for k, col3 in enumerate(numeric_cols[j+1:], j+1):
                        # Check if col3 ≈ col1 * col2
                        if self._check_multiplication_relationship(data[col1], data[col2], data[col3]):
                            relationships.append({
                                'type': 'calculated_field',
                                'columns': [col1, col2, col3],
                                'description': f'{col3} appears to be {col1} × {col2}',
                                'formula': f'{col3} = {col1} * {col2}'
                            })
        
        return relationships
    
    def _check_multiplication_relationship(self, col1, col2, col3, tolerance=0.1):
        """Check if col3 ≈ col1 * col2 within tolerance."""
        try:
            valid_mask = ~(col1.isna() | col2.isna() | col3.isna())
            if valid_mask.sum() < 5:  # Need at least 5 valid observations
                return False
            
            calculated = col1[valid_mask] * col2[valid_mask]
            actual = col3[valid_mask]
            
            # Check if the relationship holds for most values
            relative_error = abs(calculated - actual) / (abs(actual) + 1e-8)
            good_matches = (relative_error < tolerance).sum()
            
            return good_matches / len(calculated) > 0.8  # 80% of values match
        
        except:
            return False
    
    def _detect_business_rules(self, data, semantic_results):
        """Detect business rules and constraints."""
        business_rules = []
        
        # Use LLM to detect domain-specific business rules
        rules_prompt = f"""
        Based on the semantic analysis and domain understanding, identify business rules and constraints that should apply to this data.
        
        Dataset Domain: {semantic_results['dataset_context']['domain']}
        Dataset Purpose: {semantic_results['dataset_context']['purpose']}
        
        Column Analysis: {json.dumps(semantic_results['column_analysis'], indent=2)}
        
        Sample data ranges and patterns:
        {self._get_data_ranges(data)}
        
        Please identify business rules in JSON format:
        {{
            "business_rules": [
                {{
                    "rule_type": "range_constraint|logical_constraint|format_constraint|relationship_constraint",
                    "description": "Description of the business rule",
                    "columns": ["affected_columns"],
                    "constraint": "The specific constraint or rule",
                    "violations": []
                }}
            ]
        }}
        
        Examples of business rules:
        - Age should be between 0 and 120
        - Salary should be positive
        - Email should have valid format
        - Date of birth should be in the past
        - Price should be positive
        - Quantity * Price should equal Total
        """
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.1-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a business analyst who understands domain-specific constraints and business rules for data validation."},
                    {"role": "user", "content": rules_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            content = response.choices[0].message.content
            if content:
                result = json.loads(content)
                business_rules = result.get('business_rules', [])
            else:
                business_rules = self._detect_basic_business_rules(data)
            
            # Validate rules against actual data
            for rule in business_rules:
                rule['violations'] = self._check_rule_violations(data, rule)
        
        except Exception as e:
            # Fallback to basic rule detection
            business_rules = self._detect_basic_business_rules(data)
        
        return business_rules
    
    def _get_data_ranges(self, data):
        """Get data ranges for numeric columns."""
        ranges = {}
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_data = data[col].dropna()
            if len(col_data) > 0:
                ranges[col] = {
                    'min': float(col_data.min()),
                    'max': float(col_data.max()),
                    'mean': float(col_data.mean())
                }
        
        return ranges
    
    def _check_rule_violations(self, data, rule):
        """Check for violations of a specific business rule."""
        violations = []
        
        try:
            if rule['rule_type'] == 'range_constraint':
                # Extract range from constraint description
                violations = self._check_range_violations(data, rule)
            elif rule['rule_type'] == 'logical_constraint':
                violations = self._check_logical_violations(data, rule)
            # Add more rule types as needed
        
        except Exception as e:
            pass
        
        return violations[:10]  # Limit to first 10 violations
    
    def _check_range_violations(self, data, rule):
        """Check range constraint violations."""
        violations = []
        
        for col in rule['columns']:
            if col in data.columns:
                # Simple range checks (can be enhanced with regex parsing)
                col_data = data[col].dropna()
                
                # Check for negative values where they shouldn't be
                if 'positive' in rule['constraint'].lower() and (col_data < 0).any():
                    negative_indices = data[data[col] < 0].index.tolist()
                    violations.extend([{'row': idx, 'column': col, 'value': data.loc[idx, col], 'issue': 'negative value'} for idx in negative_indices[:5]])
        
        return violations
    
    def _check_logical_violations(self, data, rule):
        """Check logical constraint violations."""
        violations = []
        # Implement specific logical checks based on rule description
        return violations
    
    def _detect_basic_business_rules(self, data):
        """Detect basic business rules without LLM."""
        rules = []
        
        # Basic numeric range rules
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_data = data[col].dropna()
            if len(col_data) == 0:
                continue
            
            # Check for negative values in likely positive fields
            if any(keyword in col.lower() for keyword in ['age', 'price', 'cost', 'amount', 'quantity', 'count']):
                negative_count = (col_data < 0).sum()
                if negative_count > 0:
                    rules.append({
                        'rule_type': 'range_constraint',
                        'description': f'{col} should be positive',
                        'columns': [col],
                        'constraint': f'{col} >= 0',
                        'violations': data[data[col] < 0].index.tolist()[:5]
                    })
        
        return rules
    
    def _validate_semantic_consistency(self, data, semantic_results):
        """Validate data against semantic expectations."""
        validation_results = {}
        
        for col, col_analysis in semantic_results['column_analysis'].items():
            if col not in data.columns:
                continue
            
            col_results = {
                'semantic_type_consistency': self._check_semantic_type_consistency(data[col], col_analysis),
                'range_consistency': self._check_range_consistency(data[col], col_analysis),
                'format_consistency': self._check_format_consistency(data[col], col_analysis)
            }
            
            validation_results[col] = col_results
        
        return validation_results
    
    def _check_semantic_type_consistency(self, series, col_analysis):
        """Check if data matches expected semantic type."""
        # Implement semantic type validation
        return {'consistent': True, 'issues': []}
    
    def _check_range_consistency(self, series, col_analysis):
        """Check if data falls within expected range."""
        # Implement range validation based on expected_range
        return {'consistent': True, 'issues': []}
    
    def _check_format_consistency(self, series, col_analysis):
        """Check if data follows expected format."""
        # Implement format validation
        return {'consistent': True, 'issues': []}
