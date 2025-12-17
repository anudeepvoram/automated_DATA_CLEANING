#!/usr/bin/env python3
"""
Intelligent Data Transformation Orchestrator
Allows LLMs to intelligently call and orchestrate data transformation tools
based on data analysis and user requests.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
import json
import logging
from modules.data_transformation_toolkit import DataTransformationToolkit
from modules.smart_llm_handler import SmartLLMHandler

logger = logging.getLogger(__name__)

class IntelligentOrchestrator:
    """
    An intelligent orchestrator that allows LLMs to call data transformation tools
    based on data analysis and user requests.
    """
    
    def __init__(self):
        self.toolkit = DataTransformationToolkit()
        self.llm_handler = SmartLLMHandler()
        self.transformation_history = []
        
    def _generate_llm_plan_prompt(self, data: pd.DataFrame, user_request: str = None) -> str:
        """Generate a prompt for the LLM to create a cleaning plan."""
        sample = data.head(10)
        prompt = "You are an expert data cleaning agent. Given the following dataset sample and user request, generate a JSON cleaning plan for each column. For each column, suggest a list of steps (tool and parameters) to clean or transform the data. Only use the following tools: map_values, convert_data_type, category_standardizer, number_extractor, text_normalizer, spell_checker, case_converter, whitespace_cleaner, date_parser, date_validator, email_validator, phone_formatter, currency_converter, percentage_converter, duplicate_detector, missing_value_handler, semantic_value_mapper, derived_column_filler."
        prompt += "\n\nSample data (first 10 rows):\n"
        for col in data.columns:
            values = sample[col].dropna().unique().tolist()
            prompt += f"- {col} (type: {str(data[col].dtype)}): {values[:5]}\n"
        if user_request:
            prompt += f"\nUser request: {user_request}\n"
        prompt += "\nOutput format (JSON):\n[\n  {\n    \"column\": \"ColumnName\",\n    \"steps\": [\n      {\"tool\": \"tool_name\", \"parameters\": { ... }}, ...\n    ]\n  }, ...\n]\n"
        prompt += "\nBe concise. Only include necessary steps."
        return prompt

    def execute_llm_orchestration(self, data: pd.DataFrame, user_request: str = None) -> pd.DataFrame:
        """Use the LLM to generate and execute a cleaning plan."""
        prompt = self._generate_llm_plan_prompt(data, user_request)
        plan_json = self.llm_handler.get_llm_plan(prompt)
        try:
            # Try to extract JSON from the response (in case there's extra text)
            import re
            json_match = re.search(r'\[.*\]', plan_json, re.DOTALL)
            if json_match:
                plan = json.loads(json_match.group())
            else:
                plan = json.loads(plan_json)
        except Exception as e:
            logger.error(f"Failed to parse LLM plan: {e}\n{plan_json}")
            return data
        result = data.copy()
        for col_plan in plan:
            col = col_plan.get('column')
            steps = col_plan.get('steps', [])
            for step in steps:
                tool = step.get('tool')
                params = step.get('parameters', {})
                try:
                    if tool == 'map_values':
                        mapping = params.get('mapping', {})
                        result[col] = result[col].replace(mapping)
                    elif tool == 'convert_data_type':
                        target_type = params.get('target_type', 'numeric')
                        if target_type == 'numeric':
                            result[col] = pd.to_numeric(result[col], errors='coerce')
                        elif target_type == 'datetime':
                            result[col] = pd.to_datetime(result[col], errors='coerce')
                        elif target_type == 'string':
                            result[col] = result[col].astype(str)
                        elif target_type == 'category':
                            result[col] = result[col].astype('category')
                    else:
                        # Use toolkit for other tools
                        result[col] = self.toolkit.execute_tool(tool, result[col], **params)
                    self.transformation_history.append({
                        'column': col,
                        'tool': tool,
                        'parameters': params,
                        'reason': 'LLM Orchestration'
                    })
                except Exception as e:
                    logger.warning(f"Failed to apply {tool} to {col}: {str(e)}")
        return result

    def analyze_data_and_suggest_transformations(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze data and suggest appropriate transformations, including derived_column_filler if relevant.
        """
        suggestions = {
            'text_columns': [],
            'numeric_columns': [],
            'date_columns': [],
            'categorical_columns': [],
            'contact_columns': [],
            'quality_issues': [],
            'recommended_transformations': []
        }
        
        for col in data.columns:
            col_data = data[col]
            col_lower = col.lower()
            
            # Analyze data type and content
            if pd.api.types.is_object_dtype(col_data):
                # Text analysis
                if any(word in col_lower for word in ['name', 'title', 'description', 'comment', 'text']):
                    suggestions['text_columns'].append({
                        'column': col,
                        'issues': self._analyze_text_issues(col_data),
                        'suggested_tools': ['text_normalizer', 'spell_checker', 'case_converter', 'whitespace_cleaner']
                    })
                
                # Contact information analysis
                elif any(word in col_lower for word in ['email', 'mail']):
                    suggestions['contact_columns'].append({
                        'column': col,
                        'issues': self._analyze_email_issues(col_data),
                        'suggested_tools': ['email_validator']
                    })
                elif any(word in col_lower for word in ['phone', 'mobile', 'tel']):
                    suggestions['contact_columns'].append({
                        'column': col,
                        'issues': self._analyze_phone_issues(col_data),
                        'suggested_tools': ['phone_formatter']
                    })
                
                # Date analysis
                elif any(word in col_lower for word in ['date', 'time', 'created', 'updated']):
                    suggestions['date_columns'].append({
                        'column': col,
                        'issues': self._analyze_date_issues(col_data),
                        'suggested_tools': ['date_parser', 'date_validator']
                    })
                
                # Categorical analysis
                else:
                    suggestions['categorical_columns'].append({
                        'column': col,
                        'issues': self._analyze_categorical_issues(col_data),
                        'suggested_tools': ['category_standardizer', 'category_validator']
                    })
            
            elif pd.api.types.is_numeric_dtype(col_data):
                suggestions['numeric_columns'].append({
                    'column': col,
                    'issues': self._analyze_numeric_issues(col_data),
                    'suggested_tools': ['outlier_detector', 'range_validator']
                })
            
            # Check for currency/percentage patterns
            if any(word in col_lower for word in ['price', 'amount', 'cost', 'income', 'salary']):
                suggestions['recommended_transformations'].append({
                    'column': col,
                    'tool': 'currency_converter',
                    'reason': 'Column name suggests currency values'
                })
            
            if any(word in col_lower for word in ['percentage', 'rate', 'discount', 'commission']):
                suggestions['recommended_transformations'].append({
                    'column': col,
                    'tool': 'percentage_converter',
                    'reason': 'Column name suggests percentage values'
                })
            
            # Check for age columns
            if 'age' in col_lower:
                suggestions['recommended_transformations'].append({
                    'column': col,
                    'tool': 'number_extractor',
                    'reason': 'Column name suggests age values that may need conversion'
                })
            
            # Check for rating columns
            if 'rating' in col_lower:
                suggestions['recommended_transformations'].append({
                    'column': col,
                    'tool': 'number_extractor',
                    'reason': 'Column name suggests rating values that may need conversion'
                })
        
        # Add logic for derived columns
        columns_lower = [col.lower() for col in data.columns]
        # Total = Price × Quantity
        if all(x in columns_lower for x in ['price', 'quantity', 'total']):
            suggestions['recommended_transformations'].append({
                'column': 'all',
                'tool': 'derived_column_filler',
                'reason': 'Detected Price, Quantity, and Total columns; can fill derived values.'
            })
        # Full Name = First + Last
        if all(x in columns_lower for x in ['first', 'last', 'full']):
            suggestions['recommended_transformations'].append({
                'column': 'all',
                'tool': 'derived_column_filler',
                'reason': 'Detected First, Last, and Full Name columns; can fill derived values.'
            })
        # Age = Current Year - Birth Year
        if 'birth' in ''.join(columns_lower) and 'age' in columns_lower:
            suggestions['recommended_transformations'].append({
                'column': 'all',
                'tool': 'derived_column_filler',
                'reason': 'Detected Age and Birth columns; can fill derived values.'
            })
        # BMI = Weight / (Height²)
        if all(x in columns_lower for x in ['weight', 'height', 'bmi']):
            suggestions['recommended_transformations'].append({
                'column': 'all',
                'tool': 'derived_column_filler',
                'reason': 'Detected Weight, Height, and BMI columns; can fill derived values.'
            })
        # Discount Amount = Price × Discount %
        if all(x in columns_lower for x in ['price', 'discount', 'discount_amount']):
            suggestions['recommended_transformations'].append({
                'column': 'all',
                'tool': 'derived_column_filler',
                'reason': 'Detected Price, Discount, and Discount Amount columns; can fill derived values.'
            })
        # Net Price = Price - Discount Amount
        if all(x in columns_lower for x in ['price', 'discount_amount', 'net_price']):
            suggestions['recommended_transformations'].append({
                'column': 'all',
                'tool': 'derived_column_filler',
                'reason': 'Detected Price, Discount Amount, and Net Price columns; can fill derived values.'
            })
        # Email = Username + @ + Domain
        if all(x in columns_lower for x in ['username', 'domain', 'email']):
            suggestions['recommended_transformations'].append({
                'column': 'all',
                'tool': 'derived_column_filler',
                'reason': 'Detected Username, Domain, and Email columns; can fill derived values.'
            })
        
        # Analyze overall data quality
        suggestions['quality_issues'] = self._analyze_data_quality(data)
        
        return suggestions
    
    def _analyze_text_issues(self, data: pd.Series) -> List[str]:
        """Analyze text data for common issues."""
        issues = []
        
        # Check for extra whitespace
        if data.astype(str).str.strip().ne(data.astype(str)).any():
            issues.append('extra_whitespace')
        
        # Check for inconsistent case
        sample_values = data.dropna().astype(str).str[:10]
        if len(sample_values.unique()) > 1:
            case_variations = sample_values.str.isupper().sum()
            if 0 < case_variations < len(sample_values):
                issues.append('inconsistent_case')
        
        # Check for special characters
        if data.astype(str).str.contains(r'[^\w\s]').any():
            issues.append('special_characters')
        
        return issues
    
    def _analyze_email_issues(self, data: pd.Series) -> List[str]:
        """Analyze email data for issues."""
        issues = []
        
        # Check for invalid email format
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        invalid_emails = data.astype(str).str.match(email_pattern, na=False)
        if not invalid_emails.all():
            issues.append('invalid_format')
        
        return issues
    
    def _analyze_phone_issues(self, data: pd.Series) -> List[str]:
        """Analyze phone data for issues."""
        issues = []
        
        # Check for inconsistent formatting
        digit_counts = data.astype(str).str.replace(r'\D', '', regex=True).str.len()
        if digit_counts.nunique() > 1:
            issues.append('inconsistent_format')
        
        return issues
    
    def _analyze_date_issues(self, data: pd.Series) -> List[str]:
        """Analyze date data for issues."""
        issues = []
        
        # Try to parse dates
        try:
            parsed_dates = pd.to_datetime(data, errors='coerce')
            if parsed_dates.isna().any():
                issues.append('unparseable_dates')
        except:
            issues.append('date_parsing_failed')
        
        return issues
    
    def _analyze_categorical_issues(self, data: pd.Series) -> List[str]:
        """Analyze categorical data for issues."""
        issues = []
        
        # Check for inconsistent values
        unique_values = data.dropna().unique()
        if len(unique_values) > 20:
            issues.append('too_many_categories')
        
        # Check for similar categories
        if len(unique_values) > 1:
            issues.append('potential_standardization_needed')
        
        return issues
    
    def _analyze_numeric_issues(self, data: pd.Series) -> List[str]:
        """Analyze numeric data for issues."""
        issues = []
        
        # Only analyze if data is actually numeric (not boolean)
        if not pd.api.types.is_numeric_dtype(data) or pd.api.types.is_bool_dtype(data):
            return issues
        
        try:
            # Check for outliers
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            outliers = (data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))
            if outliers.any():
                issues.append('outliers_detected')
        except Exception as e:
            # Skip outlier detection if it fails
            pass
        
        # Check for missing values
        if data.isna().any():
            issues.append('missing_values')
        
        return issues
    
    def _analyze_data_quality(self, data: pd.DataFrame) -> List[Dict[str, Any]]:
        """Analyze overall data quality."""
        issues = []
        
        # Missing values
        missing_pct = (data.isnull().sum() / len(data)) * 100
        high_missing_cols = missing_pct[missing_pct > 50].index.tolist()
        if high_missing_cols:
            issues.append({
                'type': 'high_missing_values',
                'columns': high_missing_cols,
                'percentage': missing_pct[high_missing_cols].to_dict(),
                'suggested_tool': 'missing_value_handler'
            })
        
        # Duplicates
        duplicate_count = data.duplicated().sum()
        if duplicate_count > 0:
            issues.append({
                'type': 'duplicates',
                'count': duplicate_count,
                'suggested_tool': 'duplicate_detector'
            })
        
        return issues
    
    def execute_intelligent_cleaning(self, data: pd.DataFrame, user_request: str = None) -> pd.DataFrame:
        """
        Execute intelligent cleaning based on data analysis and user request.
        If user_request is provided, use LLM-driven orchestration.
        """
        if user_request:
            return self.execute_llm_orchestration(data, user_request)
        # Fallback to static pipeline if no user request
        result = data.copy()
        
        # Analyze data and get suggestions
        suggestions = self.analyze_data_and_suggest_transformations(data)
        
        # Execute transformations based on analysis
        for category, items in suggestions.items():
            if category in ['text_columns', 'numeric_columns', 'date_columns', 'categorical_columns', 'contact_columns']:
                for item in items:
                    col = item['column']
                    tools = item['suggested_tools']
                    
                    for tool in tools:
                        try:
                            # Handle special cases for tools that need parameters
                            if tool == 'category_validator':
                                # Skip category_validator if no valid categories provided
                                continue
                            elif tool == 'duplicate_detector':
                                # Handle duplicate detection at dataframe level
                                result = self.toolkit.execute_tool(tool, result)
                                self.transformation_history.append({
                                    'column': 'all',
                                    'tool': tool,
                                    'reason': f'Automatic analysis - {category}'
                                })
                            else:
                                result[col] = self.toolkit.execute_tool(tool, result[col])
                                self.transformation_history.append({
                                    'column': col,
                                    'tool': tool,
                                    'reason': f'Automatic analysis - {category}'
                                })
                        except Exception as e:
                            logger.warning(f"Failed to apply {tool} to {col}: {str(e)}")
        
        # Execute recommended transformations
        for rec in suggestions['recommended_transformations']:
            try:
                if rec['tool'] == 'derived_column_filler':
                    result = self.toolkit.execute_tool('derived_column_filler', result)
                else:
                    result[rec['column']] = self.toolkit.execute_tool(
                        rec['tool'], 
                        result[rec['column']]
                    )
                self.transformation_history.append({
                    'column': rec['column'],
                    'tool': rec['tool'],
                    'reason': rec['reason']
                })
            except Exception as e:
                logger.warning(f"Failed to apply {rec['tool']} to {rec['column']}: {str(e)}")
        
        # Handle quality issues
        for issue in suggestions['quality_issues']:
            if issue['type'] == 'high_missing_values':
                for col in issue['columns']:
                    try:
                        result[col] = self.toolkit.execute_tool(
                            'missing_value_handler', 
                            result[col], 
                            strategy='drop'
                        )
                        self.transformation_history.append({
                            'column': col,
                            'tool': 'missing_value_handler',
                            'reason': 'High missing values detected'
                        })
                    except Exception as e:
                        logger.warning(f"Failed to handle missing values in {col}: {str(e)}")
            
            elif issue['type'] == 'duplicates':
                try:
                    # Mark duplicates in the dataframe
                    result['duplicate_flag'] = result.duplicated()
                    self.transformation_history.append({
                        'column': 'all',
                        'tool': 'duplicate_detector',
                        'reason': f'Duplicate detection - {issue["count"]} duplicates found'
                    })
                except Exception as e:
                    logger.warning(f"Failed to detect duplicates: {str(e)}")
        
        return result
    
    def execute_llm_directed_transformation(self, data: pd.DataFrame, llm_plan: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        Execute transformations based on LLM-generated plan.
        This allows LLMs to orchestrate complex transformation pipelines.
        """
        result = data.copy()
        
        for step in llm_plan:
            tool_name = step.get('tool')
            columns = step.get('columns', [])
            parameters = step.get('parameters', {})
            reason = step.get('reason', 'LLM directed')
            
            if not tool_name:
                continue
            
            try:
                if columns:
                    for col in columns:
                        if col in result.columns:
                            result[col] = self.toolkit.execute_tool(tool_name, result[col], **parameters)
                            self.transformation_history.append({
                                'column': col,
                                'tool': tool_name,
                                'parameters': parameters,
                                'reason': reason
                            })
                else:
                    result = self.toolkit.execute_tool(tool_name, result, **parameters)
                    self.transformation_history.append({
                        'column': 'all',
                        'tool': tool_name,
                        'parameters': parameters,
                        'reason': reason
                    })
            except Exception as e:
                logger.error(f"Failed to execute {tool_name}: {str(e)}")
        
        return result
    
    def get_transformation_summary(self) -> Dict[str, Any]:
        """Get a summary of all transformations applied."""
        if not self.transformation_history:
            return {'message': 'No transformations applied yet'}
        
        summary = {
            'total_transformations': len(self.transformation_history),
            'tools_used': {},
            'columns_affected': {},
            'reasons': {}
        }
        
        for transformation in self.transformation_history:
            tool = transformation['tool']
            column = transformation['column']
            reason = transformation['reason']
            
            # Count tool usage
            summary['tools_used'][tool] = summary['tools_used'].get(tool, 0) + 1
            
            # Count column usage
            summary['columns_affected'][column] = summary['columns_affected'].get(column, 0) + 1
            
            # Count reasons
            summary['reasons'][reason] = summary['reasons'].get(reason, 0) + 1
        
        return summary
    
    def get_available_tools(self) -> Dict[str, str]:
        """Get list of available tools for LLM reference."""
        return self.toolkit.get_available_tools()
    
    def create_transformation_plan(self, data: pd.DataFrame, user_request: str) -> List[Dict[str, Any]]:
        """
        Create a transformation plan based on user request and data analysis.
        This helps LLMs understand what transformations might be needed.
        """
        plan = []
        
        # Analyze data
        suggestions = self.analyze_data_and_suggest_transformations(data)
        
        # Create plan based on user request keywords
        request_lower = user_request.lower()
        
        if any(word in request_lower for word in ['clean', 'fix', 'standardize']):
            # Apply basic cleaning to all text columns
            for item in suggestions['text_columns']:
                plan.append({
                    'tool': 'text_normalizer',
                    'columns': [item['column']],
                    'reason': 'Text normalization requested'
                })
                plan.append({
                    'tool': 'whitespace_cleaner',
                    'columns': [item['column']],
                    'reason': 'Whitespace cleaning requested'
                })
        
        if any(word in request_lower for word in ['spell', 'typo', 'correct']):
            # Apply spell checking
            for item in suggestions['text_columns']:
                plan.append({
                    'tool': 'spell_checker',
                    'columns': [item['column']],
                    'reason': 'Spell checking requested'
                })
        
        if any(word in request_lower for word in ['format', 'standardize']):
            # Apply formatting
            for item in suggestions['contact_columns']:
                if 'phone' in item['column'].lower():
                    plan.append({
                        'tool': 'phone_formatter',
                        'columns': [item['column']],
                        'reason': 'Phone formatting requested'
                    })
                elif 'email' in item['column'].lower():
                    plan.append({
                        'tool': 'email_validator',
                        'columns': [item['column']],
                        'reason': 'Email validation requested'
                    })
        
        if any(word in request_lower for word in ['date', 'time']):
            # Apply date processing
            for item in suggestions['date_columns']:
                plan.append({
                    'tool': 'date_parser',
                    'columns': [item['column']],
                    'reason': 'Date parsing requested'
                })
        
        if any(word in request_lower for word in ['currency', 'money', 'price']):
            # Apply currency conversion
            for rec in suggestions['recommended_transformations']:
                if rec['tool'] == 'currency_converter':
                    plan.append({
                        'tool': 'currency_converter',
                        'columns': [rec['column']],
                        'reason': 'Currency conversion requested'
                    })
        
        return plan

# Global instance for easy access
orchestrator = IntelligentOrchestrator() 