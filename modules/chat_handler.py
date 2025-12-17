import json
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
from groq import Groq
from modules.calculator import Calculator
from modules.data_cleaner import DataCleaner
from modules.intelligent_orchestrator import IntelligentOrchestrator

class ChatHandler:
    """Handle conversational interactions for data cleaning and analysis."""
    
    def __init__(self):
        # Using Groq's open-source LLMs for cost-effective AI analysis
        try:
            import streamlit as st
            groq_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") or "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"
        except Exception:
            groq_key = os.getenv("GROQ_API_KEY") or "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"
        self.client = Groq(api_key=groq_key)
        self.calculator = Calculator()
        self.cleaner = DataCleaner()
        self.orchestrator = IntelligentOrchestrator()
    
    def process_query(self, user_query, data, analysis_results=None, semantic_analysis=None):
        """Process user query and determine appropriate action."""
        
        # Prepare context for LLM
        context = self._prepare_context(data, analysis_results, semantic_analysis)
        
        # Get LLM response with action classification
        response = self._get_llm_response(user_query, context)
        
        return response
    
    def _prepare_context(self, data, analysis_results=None, semantic_analysis=None):
        """Prepare context information for the LLM."""
        context = {
            'data_info': {
                'shape': data.shape,
                'columns': list(data.columns),
                'dtypes': {col: str(dtype) for col, dtype in data.dtypes.items()},
                'sample_data': data.head(7).to_dict('records'),
                'missing_values': data.isnull().sum().to_dict(),
                'numeric_columns': list(data.select_dtypes(include=[np.number]).columns),
                'categorical_columns': list(data.select_dtypes(include=['object', 'category']).columns)
            }
        }
        
        if analysis_results:
            context['analysis_results'] = {}
            
            # Handle AnalysisResult objects properly
            if 'missing_values' in analysis_results:
                missing_result = analysis_results['missing_values']
                if hasattr(missing_result, 'data'):
                    context['analysis_results']['missing_percentage'] = missing_result.data.get('missing_percentage', 0)
                else:
                    context['analysis_results']['missing_percentage'] = missing_result.get('missing_percentage', 0)
            
            if 'duplicates' in analysis_results:
                dup_result = analysis_results['duplicates']
                if hasattr(dup_result, 'data'):
                    context['analysis_results']['duplicate_count'] = dup_result.data.get('count', 0)
                else:
                    context['analysis_results']['duplicate_count'] = dup_result.get('count', 0)
            
            if 'outliers' in analysis_results:
                out_result = analysis_results['outliers']
                if hasattr(out_result, 'data'):
                    context['analysis_results']['outlier_count'] = out_result.data.get('total_outliers', 0)
                else:
                    context['analysis_results']['outlier_count'] = out_result.get('total_outliers', 0)
        
        if semantic_analysis:
            context['semantic_info'] = {
                'domain': semantic_analysis.get('dataset_context', {}).get('domain', 'Unknown'),
                'column_meanings': {
                    col: info.get('business_meaning', '')
                    for col, info in semantic_analysis.get('column_analysis', {}).items()
                }
            }
        
        return context
    
    def _get_llm_response(self, user_query, context):
        """Get response from LLM with action classification."""
        
        system_prompt = """
        You are an intelligent data cleaning assistant. Your job is to understand user requests about data cleaning, analysis, and manipulation, then provide helpful responses and determine if any actions need to be taken.

        You can perform these types of actions:
        1. "show_info" - Display information about the data
        2. "modify_data" - Modify the dataset (remove rows/columns, impute values, clean data, etc.)
        3. "calculate" - Perform calculations or create derived columns
        4. "none" - Just provide information without data modification

        Available cleaning operations:
        - "drop_rows" - Remove specific rows
        - "drop_columns" - Remove specific columns
        - "impute" - Fill missing values
        - "filter" - Filter data based on conditions
        - "calculate" - Create calculated columns
        - "remove_outliers" - Remove statistical outliers
        - "remove_duplicates" - Remove duplicate rows
        - "correct_typos" - Fix spelling errors in text
        - "clean_phone" - Format phone numbers consistently
        - "clean_email" - Validate and clean email addresses
        - "clean_date" - Parse and standardize date formats
        - "clean_currency" - Convert currency strings to numbers
        - "clean_percentage" - Convert percentage strings to decimals
        - "clean_text_case" - Standardize text case (title, upper, lower, sentence)
        - "clean_whitespace" - Remove extra whitespace and normalize spacing
        - "map_values" - Map categorical values to new values (e.g., "Excellent" -> 5, "Bad" -> 0)
        - "convert_data_type" - Convert column data types (string to numeric, etc.)
        - "standardize_categories" - Standardize categorical values
        - "extract_numbers" - Extract numeric values from text
        - "intelligent_cleaning" - Use the intelligent orchestrator for comprehensive cleaning
        - "derived_column_filler" - Intelligently fill missing derived columns (e.g., Total=Price×Quantity, Full Name=First+Last)

        For data modification requests, you should provide specific operations that can be executed safely.

        Always respond in JSON format with this structure:
        {
            "message": "Your helpful response to the user",
            "action": "show_info|modify_data|calculate|none",
            "operation": {
                "type": "operation_type",
                "parameters": {
                    "specific_parameters_for_the_operation"
                }
            },
            "explanation": "Brief explanation of what will be done"
        }
        """
        
        user_prompt = f"""
        User Query: {user_query}
        
        Current Dataset Context:
        {json.dumps(context, indent=2)}
        
        Please analyze this request and provide an appropriate response with the required action.
        
        Examples of operations you can handle:
        - "remove row 4" -> drop specific row
        - "remove last column" -> drop last column  
        - "impute missing values with mean" -> imputation
        - "remove outliers" -> outlier removal
        - "show me statistics for column X" -> show information
        - "calculate total = price * quantity" -> create calculated column
        - "filter rows where age > 25" -> filter data
        - "fix typos in comments" -> correct spelling errors
        - "format phone numbers" -> standardize phone number format
        - "clean email addresses" -> validate and clean emails
        - "parse dates" -> convert date strings to datetime
        - "convert currency to numbers" -> extract numeric values from currency
        - "standardize text case" -> apply consistent text formatting
        - "remove extra whitespace" -> clean up spacing issues
        - "change Excellent and Bad to 5 and 0 in Rating column" -> map_values with mapping
        - "convert Age column to numeric" -> convert_data_type
        - "standardize Gender values" -> standardize_categories
        - "extract numbers from Income column" -> extract_numbers
        - "clean my data intelligently" -> intelligent_cleaning
        - "fill missing derived columns" -> derived_column_filler
        """
        
        try:
            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            content = response.choices[0].message.content
            result = json.loads(content) if content else {}
            
            # Validate and clean the response
            return self._validate_response(result, user_query, context)
        
        except Exception as e:
            return {
                "message": f"I apologize, but I encountered an error processing your request: {str(e)}. Could you please rephrase your question?",
                "action": "none",
                "operation": None,
                "explanation": "Error in processing"
            }
    
    def _validate_response(self, response, user_query, context):
        """Validate and enhance LLM response."""
        # Ensure required fields exist
        if 'message' not in response:
            response['message'] = "I understand your request."
        
        if 'action' not in response:
            response['action'] = 'none'
        
        if 'operation' not in response:
            response['operation'] = None
        
        if 'explanation' not in response:
            response['explanation'] = "No specific operation required."
        
        # Validate action type
        valid_actions = ['show_info', 'modify_data', 'calculate', 'none']
        if response['action'] not in valid_actions:
            response['action'] = 'none'
        
        return response
    
    def execute_data_operation(self, data, operation):
        """Execute data operation based on LLM-determined parameters."""
        if not operation:
            return data
        
        operation_type = operation.get('type', '')
        parameters = operation.get('parameters', {})
        
        try:
            if operation_type == 'drop_rows':
                return self._execute_drop_rows(data, parameters)
            
            elif operation_type == 'drop_columns':
                return self._execute_drop_columns(data, parameters)
            
            elif operation_type == 'impute':
                return self._execute_imputation(data, parameters)
            
            elif operation_type == 'filter':
                return self._execute_filter(data, parameters)
            
            elif operation_type == 'calculate':
                return self._execute_calculation(data, parameters)
            
            elif operation_type == 'remove_outliers':
                return self._execute_outlier_removal(data, parameters)
            
            elif operation_type == 'remove_duplicates':
                return self._execute_duplicate_removal(data, parameters)
            
            elif operation_type == 'correct_typos':
                return self._execute_typo_correction(data, parameters)
            
            elif operation_type == 'clean_phone':
                return self._execute_phone_cleaning(data, parameters)
            
            elif operation_type == 'clean_email':
                return self._execute_email_cleaning(data, parameters)
            
            elif operation_type == 'clean_date':
                return self._execute_date_cleaning(data, parameters)
            
            elif operation_type == 'clean_currency':
                return self._execute_currency_cleaning(data, parameters)
            
            elif operation_type == 'clean_percentage':
                return self._execute_percentage_cleaning(data, parameters)
            
            elif operation_type == 'clean_text_case':
                return self._execute_text_case_cleaning(data, parameters)
            
            elif operation_type == 'clean_whitespace':
                return self._execute_whitespace_cleaning(data, parameters)
            
            elif operation_type == 'map_values':
                return self._execute_value_mapping(data, parameters)
            
            elif operation_type == 'convert_data_type':
                return self._execute_data_type_conversion(data, parameters)
            
            elif operation_type == 'standardize_categories':
                return self._execute_category_standardization(data, parameters)
            
            elif operation_type == 'extract_numbers':
                return self._execute_number_extraction(data, parameters)
            
            elif operation_type == 'intelligent_cleaning':
                return self._execute_intelligent_cleaning(data, parameters)
            
            elif operation_type == 'derived_column_filler':
                return self._execute_derived_column_filling(data, parameters)
            
            else:
                raise ValueError(f"Unknown operation type: {operation_type}")
        
        except Exception as e:
            raise ValueError(f"Error executing {operation_type}: {str(e)}")
    
    def _execute_drop_rows(self, data, parameters):
        """Execute row dropping operation."""
        if 'indices' in parameters:
            # Drop specific row indices
            indices = parameters['indices']
            if isinstance(indices, int):
                indices = [indices]
            return data.drop(index=indices)
        
        elif 'condition' in parameters:
            # Drop rows based on condition
            condition = parameters['condition']
            # This would need more sophisticated parsing for safety
            return data
        
        elif 'last_n' in parameters:
            # Drop last N rows
            n = parameters['last_n']
            return data.iloc[:-n]
        
        elif 'first_n' in parameters:
            # Drop first N rows
            n = parameters['first_n']
            return data.iloc[n:]
        
        return data
    
    def _execute_drop_columns(self, data, parameters):
        """Execute column dropping operation."""
        if 'columns' in parameters:
            columns = parameters['columns']
            if isinstance(columns, str):
                columns = [columns]
            return data.drop(columns=columns, errors='ignore')
        
        elif 'last_n' in parameters:
            # Drop last N columns
            n = parameters['last_n']
            cols_to_drop = data.columns[-n:]
            return data.drop(columns=cols_to_drop)
        
        elif 'first_n' in parameters:
            # Drop first N columns
            n = parameters['first_n']
            cols_to_drop = data.columns[:n]
            return data.drop(columns=cols_to_drop)
        
        return data
    
    def _execute_imputation(self, data, parameters):
        """Execute imputation operation."""
        method = parameters.get('method', 'mean')
        columns = parameters.get('columns', [])
        
        if not columns:
            columns = data.columns
        
        data_copy = data.copy()
        
        for col in columns:
            if col not in data.columns:
                continue
            
            if method == 'mean' and pd.api.types.is_numeric_dtype(data[col]):
                data_copy[col] = data_copy[col].fillna(data_copy[col].mean())
            elif method == 'median' and pd.api.types.is_numeric_dtype(data[col]):
                data_copy[col] = data_copy[col].fillna(data_copy[col].median())
            elif method == 'mode':
                mode_val = data_copy[col].mode()
                if len(mode_val) > 0:
                    data_copy[col] = data_copy[col].fillna(mode_val[0])
            elif method == 'forward_fill':
                data_copy[col] = data_copy[col].fillna(method='ffill')
            elif method == 'backward_fill':
                data_copy[col] = data_copy[col].fillna(method='bfill')
        
        return data_copy
    
    def _execute_filter(self, data, parameters):
        """Execute data filtering operation."""
        # This would need more sophisticated and safe query parsing
        # For now, implement basic filtering
        return data
    
    def _execute_calculation(self, data, parameters):
        """Execute calculation operation."""
        formula = parameters.get('formula', '')
        new_column = parameters.get('new_column', 'calculated_column')
        
        if not formula:
            return data
        
        try:
            return self.calculator.calculate_derived_column(data, formula, new_column)
        except Exception as e:
            raise ValueError(f"Error in calculation: {str(e)}")
    
    def _execute_outlier_removal(self, data, parameters):
        """Execute outlier removal operation."""
        method = parameters.get('method', 'iqr')
        columns = parameters.get('columns', [])
        
        if not columns:
            columns = data.select_dtypes(include=[np.number]).columns
        
        data_copy = data.copy()
        
        for col in columns:
            if col not in data.columns:
                continue
            
            try:
                bounds = self.calculator.calculate_outlier_bounds(data_copy, col, method)
                lower = bounds['lower_bound']
                upper = bounds['upper_bound']
                data_copy = data_copy[(data_copy[col] >= lower) & (data_copy[col] <= upper)]
            except:
                continue
        
        return data_copy
    
    def _execute_duplicate_removal(self, data, parameters):
        """Execute duplicate removal operation."""
        subset = parameters.get('subset', None)
        keep = parameters.get('keep', 'first')
        
        return data.drop_duplicates(subset=subset, keep=keep)
    
    def _execute_typo_correction(self, data, parameters):
        """Execute typo correction operation."""
        columns = parameters.get('columns', [])
        
        if not columns:
            # Try to find text columns
            text_columns = list(data.select_dtypes(include=['object']).columns)
            columns = [col for col in text_columns if col.lower() in ['comments', 'description', 'review', 'text']]
        
        cleaned_data = data.copy()
        
        # Import intelligent cleaner for typo correction
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_comments(data[col])
            
            return cleaned_data
        except ImportError:
            # Fallback: basic text cleaning
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = data[col].astype(str).str.strip()
            
            return cleaned_data
    
    def _execute_phone_cleaning(self, data, parameters):
        """Execute phone number cleaning operation."""
        columns = parameters.get('columns', [])
        
        if not columns:
            # Try to find phone columns
            phone_columns = [col for col in data.columns if 'phone' in col.lower() or 'mobile' in col.lower()]
            columns = phone_columns
        
        cleaned_data = data.copy()
        
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_phone(data[col])
            
            return cleaned_data
        except ImportError:
            return data
    
    def _execute_email_cleaning(self, data, parameters):
        """Execute email cleaning operation."""
        columns = parameters.get('columns', [])
        
        if not columns:
            # Try to find email columns
            email_columns = [col for col in data.columns if 'email' in col.lower()]
            columns = email_columns
        
        cleaned_data = data.copy()
        
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_email(data[col])
            
            return cleaned_data
        except ImportError:
            return data
    
    def _execute_date_cleaning(self, data, parameters):
        """Execute date cleaning operation."""
        columns = parameters.get('columns', [])
        
        if not columns:
            # Try to find date columns
            date_columns = [col for col in data.columns if 'date' in col.lower() or 'time' in col.lower()]
            columns = date_columns
        
        cleaned_data = data.copy()
        
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_date(data[col])
            
            return cleaned_data
        except ImportError:
            return data
    
    def _execute_currency_cleaning(self, data, parameters):
        """Execute currency cleaning operation."""
        columns = parameters.get('columns', [])
        currency_symbol = parameters.get('currency_symbol', '$')
        
        if not columns:
            # Try to find currency columns
            currency_columns = [col for col in data.columns if any(word in col.lower() for word in ['price', 'amount', 'cost', 'income', 'salary'])]
            columns = currency_columns
        
        cleaned_data = data.copy()
        
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_currency(data[col], currency_symbol)
            
            return cleaned_data
        except ImportError:
            return data
    
    def _execute_percentage_cleaning(self, data, parameters):
        """Execute percentage cleaning operation."""
        columns = parameters.get('columns', [])
        
        if not columns:
            # Try to find percentage columns
            percentage_columns = [col for col in data.columns if any(word in col.lower() for word in ['percentage', 'rate', 'discount', 'commission'])]
            columns = percentage_columns
        
        cleaned_data = data.copy()
        
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_percentage(data[col])
            
            return cleaned_data
        except ImportError:
            return data
    
    def _execute_text_case_cleaning(self, data, parameters):
        """Execute text case cleaning operation."""
        columns = parameters.get('columns', [])
        case_type = parameters.get('case_type', 'title')
        
        if not columns:
            # Try to find text columns
            text_columns = list(data.select_dtypes(include=['object']).columns)
            columns = text_columns
        
        cleaned_data = data.copy()
        
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_text_case(data[col], case_type)
            
            return cleaned_data
        except ImportError:
            return data
    
    def _execute_whitespace_cleaning(self, data, parameters):
        """Execute whitespace cleaning operation."""
        columns = parameters.get('columns', [])
        
        if not columns:
            # Try to find text columns
            text_columns = list(data.select_dtypes(include=['object']).columns)
            columns = text_columns
        
        cleaned_data = data.copy()
        
        try:
            import modules.intelligent_cleaner as intelligent_cleaner
            
            for col in columns:
                if col in data.columns:
                    cleaned_data[col] = intelligent_cleaner.clean_whitespace(data[col])
            
            return cleaned_data
        except ImportError:
            return data
    
    def get_column_info(self, data, column_name):
        """Get detailed information about a specific column."""
        if column_name not in data.columns:
            return f"Column '{column_name}' not found in the dataset."
        
        col_data = data[column_name]
        
        info = {
            'name': column_name,
            'dtype': str(col_data.dtype),
            'total_count': len(col_data),
            'non_null_count': col_data.count(),
            'null_count': col_data.isnull().sum(),
            'null_percentage': (col_data.isnull().sum() / len(col_data)) * 100,
            'unique_count': col_data.nunique()
        }
        
        if pd.api.types.is_numeric_dtype(col_data):
            stats = self.calculator.calculate_column_statistics(data, column_name)
            info.update(stats)
        else:
            # Categorical data info
            value_counts = col_data.value_counts().head(10)
            info['top_values'] = value_counts.to_dict()
        
        return info
    
    def suggest_cleaning_actions(self, data, analysis_results=None):
        """Suggest cleaning actions based on data analysis."""
        suggestions = []
        
        # Missing values suggestions
        missing_pct = (data.isnull().sum() / len(data)) * 100
        high_missing_cols = missing_pct[missing_pct > 50].index.tolist()
        
        if high_missing_cols:
            suggestions.append(f"Consider dropping columns with >50% missing values: {high_missing_cols}")
        
        medium_missing_cols = missing_pct[(missing_pct > 10) & (missing_pct <= 50)].index.tolist()
        if medium_missing_cols:
            suggestions.append(f"Consider imputing missing values in: {medium_missing_cols}")
        
        # Duplicate suggestions
        duplicate_count = data.duplicated().sum()
        if duplicate_count > 0:
            suggestions.append(f"Remove {duplicate_count} duplicate rows")
        
        # Data type suggestions
        for col in data.columns:
            if data[col].dtype == 'object':
                try:
                    pd.to_numeric(data[col], errors='raise')
                    suggestions.append(f"Convert '{col}' to numeric type")
                except:
                    pass
        
        return suggestions
    
    def execute_intelligent_transformation(self, data: pd.DataFrame, user_request: str) -> pd.DataFrame:
        """
        Execute intelligent data transformation using the orchestrator.
        This is the main method for LLM-directed transformations.
        """
        try:
            # First, analyze the data and get suggestions
            analysis = self.orchestrator.analyze_data_and_suggest_transformations(data)
            
            # Create a transformation plan based on user request
            plan = self.orchestrator.create_transformation_plan(data, user_request)
            
            # Execute the intelligent cleaning
            cleaned_data = self.orchestrator.execute_intelligent_cleaning(data, user_request)
            
            # Get transformation summary
            summary = self.orchestrator.get_transformation_summary()
            
            return cleaned_data, analysis, plan, summary
            
        except Exception as e:
            print(f"Error in intelligent transformation: {str(e)}")
            return data, {}, [], {}
    
    def get_available_transformation_tools(self) -> Dict[str, str]:
        """Get list of available transformation tools for LLM reference."""
        tools = self.orchestrator.get_available_tools()
        # Add derived_column_filler if not present
        if 'derived_column_filler' not in tools:
            tools['derived_column_filler'] = 'Intelligently fill missing derived columns (Total=Price×Quantity, Full Name=First+Last, etc.)'
        return tools
    
    def _execute_value_mapping(self, data, parameters):
        """Execute value mapping operation (e.g., 'Excellent' -> 5, 'Bad' -> 0)."""
        column = parameters.get('column', '')
        mapping = parameters.get('mapping', {})
        
        if not column or column not in data.columns:
            raise ValueError(f"Column '{column}' not found in dataset")
        
        if not mapping:
            raise ValueError("No mapping provided")
        
        cleaned_data = data.copy()
        cleaned_data[column] = cleaned_data[column].replace(mapping)
        
        return cleaned_data
    
    def _execute_data_type_conversion(self, data, parameters):
        """Execute data type conversion operation."""
        column = parameters.get('column', '')
        target_type = parameters.get('target_type', 'numeric')
        
        if not column or column not in data.columns:
            raise ValueError(f"Column '{column}' not found in dataset")
        
        cleaned_data = data.copy()
        
        try:
            if target_type == 'numeric':
                cleaned_data[column] = pd.to_numeric(cleaned_data[column], errors='coerce')
            elif target_type == 'datetime':
                cleaned_data[column] = pd.to_datetime(cleaned_data[column], errors='coerce')
            elif target_type == 'string':
                cleaned_data[column] = cleaned_data[column].astype(str)
            elif target_type == 'category':
                cleaned_data[column] = cleaned_data[column].astype('category')
            else:
                raise ValueError(f"Unsupported target type: {target_type}")
            
            return cleaned_data
        except Exception as e:
            raise ValueError(f"Error converting {column} to {target_type}: {str(e)}")
    
    def _execute_category_standardization(self, data, parameters):
        """Execute category standardization operation."""
        column = parameters.get('column', '')
        
        if not column or column not in data.columns:
            raise ValueError(f"Column '{column}' not found in dataset")
        
        cleaned_data = data.copy()
        
        try:
            # Use the data transformation toolkit
            toolkit = self.orchestrator.toolkit
            cleaned_data[column] = toolkit.execute_tool('category_standardizer', cleaned_data[column])
            return cleaned_data
        except Exception as e:
            raise ValueError(f"Error standardizing categories in {column}: {str(e)}")
    
    def _execute_number_extraction(self, data, parameters):
        """Execute number extraction operation."""
        column = parameters.get('column', '')
        
        if not column or column not in data.columns:
            raise ValueError(f"Column '{column}' not found in dataset")
        
        cleaned_data = data.copy()
        
        try:
            # Use the data transformation toolkit
            toolkit = self.orchestrator.toolkit
            cleaned_data[column] = toolkit.execute_tool('number_extractor', cleaned_data[column])
            return cleaned_data
        except Exception as e:
            raise ValueError(f"Error extracting numbers from {column}: {str(e)}")
    
    def _execute_intelligent_cleaning(self, data, parameters):
        """Execute intelligent cleaning using the orchestrator."""
        user_request = parameters.get('user_request', 'Clean the data intelligently')
        
        try:
            cleaned_data = self.orchestrator.execute_intelligent_cleaning(data, user_request)
            return cleaned_data
        except Exception as e:
            raise ValueError(f"Error in intelligent cleaning: {str(e)}")

    def _execute_derived_column_filling(self, data, parameters):
        """Execute derived column filling operation using the toolkit."""
        toolkit = self.orchestrator.toolkit
        return toolkit.execute_tool('derived_column_filler', data)
