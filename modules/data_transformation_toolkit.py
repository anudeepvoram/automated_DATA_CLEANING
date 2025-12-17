#!/usr/bin/env python3
"""
Comprehensive Data Transformation Toolkit
A collection of specialized libraries for data cleaning and transformation
that can be intelligently called and orchestrated by LLMs.
"""

import pandas as pd
import numpy as np
import re
import unicodedata
from typing import Dict, List, Any, Optional, Union
from datetime import datetime, timedelta
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataTransformationToolkit:
    """
    A comprehensive toolkit for data transformations that LLMs can intelligently call.
    Each method is designed to be self-contained and handle specific transformation tasks.
    """
    
    def __init__(self):
        self.tool_registry = {
            # Text Processing Tools
            'text_normalizer': self.normalize_text,
            'spell_checker': self.correct_spelling,
            'case_converter': self.convert_case,
            'whitespace_cleaner': self.clean_whitespace,
            'special_char_remover': self.remove_special_chars,
            'text_extractor': self.extract_text_patterns,
            
            # Numeric Processing Tools
            'number_extractor': self.extract_numbers,
            'currency_converter': self.convert_currency,
            'percentage_converter': self.convert_percentage,
            'unit_converter': self.convert_units,
            'range_validator': self.validate_numeric_range,
            'outlier_detector': self.detect_outliers,
            
            # Date/Time Processing Tools
            'date_parser': self.parse_dates,
            'date_formatter': self.format_dates,
            'date_validator': self.validate_dates,
            'time_extractor': self.extract_time,
            'date_calculator': self.calculate_date_differences,
            'smart_date_parser': self.smart_date_parser,
            
            # Contact Information Tools
            'phone_formatter': self.format_phone_numbers,
            'email_validator': self.validate_emails,
            'address_parser': self.parse_addresses,
            'name_parser': self.parse_names,
            
            # Categorical Data Tools
            'category_standardizer': self.standardize_categories,
            'category_encoder': self.encode_categories,
            'category_validator': self.validate_categories,
            'category_merger': self.merge_similar_categories,
            
            # Data Quality Tools
            'missing_value_handler': self.handle_missing_values,
            'duplicate_detector': self.detect_duplicates,
            'data_type_converter': self.convert_data_types,
            'consistency_checker': self.check_data_consistency,
            
            # Advanced Processing Tools
            'geographic_standardizer': self.standardize_geographic_data,
            'business_logic_validator': self.validate_business_logic,
            'data_enricher': self.enrich_data,
            'data_aggregator': self.aggregate_data,
            'semantic_value_mapper': self.semantic_value_mapper,
            'derived_column_filler': self.derived_column_filler
        }
    
    def get_available_tools(self) -> Dict[str, str]:
        """Return a list of available tools with descriptions."""
        tool_descriptions = {
            'text_normalizer': 'Normalize text by removing extra spaces, special characters, and standardizing format',
            'spell_checker': 'Correct spelling errors in text using dictionary-based correction',
            'case_converter': 'Convert text case (upper, lower, title, sentence)',
            'whitespace_cleaner': 'Remove extra whitespace and normalize spacing',
            'special_char_remover': 'Remove or replace special characters',
            'text_extractor': 'Extract specific text patterns using regex',
            
            'number_extractor': 'Extract numeric values from text strings',
            'currency_converter': 'Convert currency strings to numeric values',
            'percentage_converter': 'Convert percentage strings to decimal values',
            'unit_converter': 'Convert between different units (kg to lbs, etc.)',
            'range_validator': 'Validate if numbers fall within expected ranges',
            'outlier_detector': 'Detect statistical outliers in numeric data',
            
            'date_parser': 'Parse various date formats into datetime objects',
            'date_formatter': 'Format dates into consistent string format',
            'date_validator': 'Validate if dates are reasonable and consistent',
            'time_extractor': 'Extract time components from datetime strings',
            'date_calculator': 'Calculate differences between dates',
            'smart_date_parser': 'Robustly parse dates and impute missing values',
            
            'phone_formatter': 'Format phone numbers into consistent format',
            'email_validator': 'Validate email addresses and clean them',
            'address_parser': 'Parse and standardize address components',
            'name_parser': 'Parse full names into first, middle, last components',
            
            'category_standardizer': 'Standardize categorical values (e.g., gender, country)',
            'category_encoder': 'Encode categorical variables to numeric',
            'category_validator': 'Validate categorical values against known lists',
            'category_merger': 'Merge similar categories based on similarity',
            
            'missing_value_handler': 'Handle missing values with various strategies',
            'duplicate_detector': 'Detect and handle duplicate records',
            'data_type_converter': 'Convert data types safely',
            'consistency_checker': 'Check for logical consistency in data',
            
            'geographic_standardizer': 'Standardize country, state, city names',
            'business_logic_validator': 'Validate data against business rules',
            'data_enricher': 'Enrich data with additional information',
            'data_aggregator': 'Aggregate data at different levels',
            'semantic_value_mapper': 'Map semantic values (e.g., "Excellent"->5, "Bad"->0) for ratings/categories',
            'derived_column_filler': 'Intelligently fill missing derived columns (Total=Price×Quantity, Full Name=First+Last, etc.)'
        }
        return tool_descriptions
    
    def execute_tool(self, tool_name: str, data: Union[pd.Series, pd.DataFrame], **kwargs) -> Union[pd.Series, pd.DataFrame]:
        """Execute a specific tool from the toolkit."""
        if tool_name not in self.tool_registry:
            raise ValueError(f"Tool '{tool_name}' not found. Available tools: {list(self.tool_registry.keys())}")
        
        try:
            logger.info(f"Executing tool: {tool_name}")
            result = self.tool_registry[tool_name](data, **kwargs)
            logger.info(f"Tool {tool_name} completed successfully")
            return result
        except Exception as e:
            logger.error(f"Error executing tool {tool_name}: {str(e)}")
            raise
    
    def execute_pipeline(self, pipeline: List[Dict[str, Any]], data: pd.DataFrame) -> pd.DataFrame:
        """Execute a series of transformations defined by the LLM."""
        result = data.copy()
        
        for step in pipeline:
            tool_name = step['tool']
            columns = step.get('columns', [])
            parameters = step.get('parameters', {})
            
            if columns:
                for col in columns:
                    if col in result.columns:
                        result[col] = self.execute_tool(tool_name, result[col], **parameters)
            else:
                result = self.execute_tool(tool_name, result, **parameters)
        
        return result
    
    # ============================================================================
    # TEXT PROCESSING TOOLS
    # ============================================================================
    
    def normalize_text(self, data: pd.Series, **kwargs) -> pd.Series:
        """Normalize text by removing extra spaces, special characters, and standardizing format."""
        def normalize(text):
            if pd.isna(text) or not isinstance(text, str):
                return text
            # Normalize unicode
            text = unicodedata.normalize('NFKC', text)
            # Remove extra whitespace
            text = re.sub(r'\s+', ' ', text)
            # Remove control characters
            text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C')
            return text.strip()
        
        return data.apply(normalize)
    
    def correct_spelling(self, data: pd.Series, **kwargs) -> pd.Series:
        """Correct spelling errors in text using dictionary-based correction."""
        try:
            from spellchecker import SpellChecker
            spell = SpellChecker()
            
            def correct_text(text):
                if pd.isna(text) or not isinstance(text, str):
                    return text
                words = text.split()
                corrected_words = []
                for word in words:
                    if word.isalpha() and len(word) > 2:
                        correction = spell.correction(word)
                        corrected_words.append(correction if correction else word)
                    else:
                        corrected_words.append(word)
                return ' '.join(corrected_words)
            
            return data.apply(correct_text)
        except ImportError:
            logger.warning("SpellChecker not available, returning original text")
            return data
    
    def convert_case(self, data: pd.Series, case_type: str = 'title', **kwargs) -> pd.Series:
        """Convert text case (upper, lower, title, sentence)."""
        def apply_case(text):
            if pd.isna(text) or not isinstance(text, str):
                return text
            text = text.strip()
            if case_type == 'title':
                return text.title()
            elif case_type == 'upper':
                return text.upper()
            elif case_type == 'lower':
                return text.lower()
            elif case_type == 'sentence':
                return text.capitalize()
            return text
        
        return data.apply(apply_case)
    
    def clean_whitespace(self, data: pd.Series, **kwargs) -> pd.Series:
        """Remove extra whitespace and normalize spacing."""
        def clean_space(text):
            if pd.isna(text) or not isinstance(text, str):
                return text
            text = unicodedata.normalize('NFKC', text)
            text = re.sub(r'\s+', ' ', text)
            return text.strip()
        
        return data.apply(clean_space)
    
    def remove_special_chars(self, data: pd.Series, chars_to_remove: str = '', **kwargs) -> pd.Series:
        """Remove or replace special characters."""
        def clean_chars(text):
            if pd.isna(text) or not isinstance(text, str):
                return text
            if chars_to_remove:
                for char in chars_to_remove:
                    text = text.replace(char, '')
            text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C')
            return text.strip()
        
        return data.apply(clean_chars)
    
    def extract_text_patterns(self, data: pd.Series, pattern: str, **kwargs) -> pd.Series:
        """Extract specific text patterns using regex."""
        def extract(text):
            if pd.isna(text) or not isinstance(text, str):
                return np.nan
            matches = re.findall(pattern, text)
            return matches[0] if matches else np.nan
        
        return data.apply(extract)
    
    # ============================================================================
    # NUMERIC PROCESSING TOOLS
    # ============================================================================
    
    def extract_numbers(self, data: pd.Series, **kwargs) -> pd.Series:
        """Extract numeric values from text strings."""
        def extract_num(val):
            if pd.isna(val):
                return np.nan
            if isinstance(val, (int, float)):
                return val
            val_str = str(val).lower().strip()
            
            # Handle text numbers
            text_to_num = {
                'twenty five': 25, 'twenty-five': 25, 'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
                'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90, 'one hundred': 100,
                'thirty thousand': 30000, 'fifty thousand': 50000, 'one hundred thousand': 100000
            }
            
            if val_str in text_to_num:
                return text_to_num[val_str]
            
            # Extract numeric values
            numbers = re.findall(r'\d+\.?\d*', val_str)
            return float(numbers[0]) if numbers else np.nan
        
        return data.apply(extract_num)
    
    def convert_currency(self, data: pd.Series, currency_symbol: str = '$', **kwargs) -> pd.Series:
        """Convert currency strings to numeric values."""
        def convert_curr(val):
            if pd.isna(val):
                return np.nan
            if isinstance(val, (int, float)):
                return val
            val_str = str(val).replace(currency_symbol, '').replace(',', '').strip()
            text_to_num = {
                'one thousand': 1000, 'two thousand': 2000, 'five thousand': 5000,
                'ten thousand': 10000, 'fifty thousand': 50000, 'one hundred thousand': 100000,
                'thirty thousand': 30000, 'fifty thousand': 50000, 'one hundred thousand': 100000,
                'usd 1 million': 1000000, 'one million': 1000000
            }
            val_lower = val_str.lower()
            if val_lower in text_to_num:
                return text_to_num[val_lower]
            numbers = re.findall(r'\d+\.?\d*', val_str)
            return float(numbers[0]) if numbers else np.nan
        
        return data.apply(convert_curr)
    
    def convert_percentage(self, data: pd.Series, **kwargs) -> pd.Series:
        """Convert percentage strings to decimal values."""
        def convert_pct(val):
            if pd.isna(val):
                return np.nan
            if isinstance(val, (int, float)):
                return val / 100 if val > 1 else val
            val_str = str(val).replace('%', '').strip()
            try:
                num = float(val_str)
                return num / 100 if num > 1 else num
            except:
                return np.nan
        
        return data.apply(convert_pct)
    
    def convert_units(self, data: pd.Series, from_unit: str, to_unit: str, **kwargs) -> pd.Series:
        """Convert between different units."""
        # Basic unit conversions
        conversions = {
            ('kg', 'lbs'): lambda x: x * 2.20462,
            ('lbs', 'kg'): lambda x: x / 2.20462,
            ('km', 'miles'): lambda x: x * 0.621371,
            ('miles', 'km'): lambda x: x / 0.621371,
            ('celsius', 'fahrenheit'): lambda x: (x * 9/5) + 32,
            ('fahrenheit', 'celsius'): lambda x: (x - 32) * 5/9
        }
        
        conversion_key = (from_unit.lower(), to_unit.lower())
        if conversion_key in conversions:
            return data.apply(conversions[conversion_key])
        else:
            logger.warning(f"Unit conversion from {from_unit} to {to_unit} not supported")
            return data
    
    def validate_numeric_range(self, data: pd.Series, min_val: float = None, max_val: float = None, **kwargs) -> pd.Series:
        """Validate if numbers fall within expected ranges."""
        def validate(val):
            if pd.isna(val):
                return val
            if min_val is not None and val < min_val:
                return np.nan
            if max_val is not None and val > max_val:
                return np.nan
            return val
        
        return data.apply(validate)
    
    def detect_outliers(self, data: pd.Series, method: str = 'iqr', **kwargs) -> pd.Series:
        """Detect statistical outliers in numeric data."""
        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            def mark_outlier(val):
                if pd.isna(val):
                    return val
                return 'OUTLIER' if val < lower_bound or val > upper_bound else val
            
            return data.apply(mark_outlier)
        else:
            return data
    
    # ============================================================================
    # DATE/TIME PROCESSING TOOLS
    # ============================================================================
    
    def parse_dates(self, data: pd.Series, **kwargs) -> pd.Series:
        """Parse various date formats into datetime objects."""
        def parse_date(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).strip()
            formats = [
                '%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y', '%Y/%m/%d',
                '%m-%d-%Y', '%d-%m-%Y', '%b %d, %Y', '%B %d, %Y'
            ]
            for fmt in formats:
                try:
                    return pd.to_datetime(val_str, format=fmt)
                except:
                    continue
            try:
                return pd.to_datetime(val_str)
            except:
                return np.nan
        
        return data.apply(parse_date)
    
    def format_dates(self, data: pd.Series, format_str: str = '%Y-%m-%d', **kwargs) -> pd.Series:
        """Format dates into consistent string format."""
        def format_date(val):
            if pd.isna(val):
                return np.nan
            try:
                if isinstance(val, str):
                    val = pd.to_datetime(val)
                return val.strftime(format_str)
            except:
                return np.nan
        
        return data.apply(format_date)
    
    def validate_dates(self, data: pd.Series, min_date: str = None, max_date: str = None, **kwargs) -> pd.Series:
        """Validate if dates are reasonable and consistent."""
        min_dt = pd.to_datetime(min_date) if min_date else None
        max_dt = pd.to_datetime(max_date) if max_date else None
        
        def validate_date(val):
            if pd.isna(val):
                return val
            try:
                if isinstance(val, str):
                    val = pd.to_datetime(val)
                if min_dt and val < min_dt:
                    return np.nan
                if max_dt and val > max_dt:
                    return np.nan
                return val
            except:
                return np.nan
        
        return data.apply(validate_date)
    
    def extract_time(self, data: pd.Series, **kwargs) -> pd.Series:
        """Extract time components from datetime strings."""
        def extract_time_component(val):
            if pd.isna(val):
                return np.nan
            try:
                if isinstance(val, str):
                    val = pd.to_datetime(val)
                return val.time()
            except:
                return np.nan
        
        return data.apply(extract_time_component)
    
    def calculate_date_differences(self, data: pd.Series, reference_date: str = None, **kwargs) -> pd.Series:
        """Calculate differences between dates."""
        ref_dt = pd.to_datetime(reference_date) if reference_date else pd.Timestamp.now()
        
        def calc_diff(val):
            if pd.isna(val):
                return np.nan
            try:
                if isinstance(val, str):
                    val = pd.to_datetime(val)
                return (val - ref_dt).days
            except:
                return np.nan
        
        return data.apply(calc_diff)
    
    def smart_date_parser(self, data: pd.Series, impute: bool = True, impute_strategy: str = 'mode', **kwargs) -> pd.Series:
        """Robustly parse dates and impute missing values."""
        import pandas as pd
        import numpy as np
        from datetime import datetime, timedelta

        def parse_single(val):
            if pd.isna(val):
                return np.nan
            # Try pandas to_datetime
            try:
                dt = pd.to_datetime(val, errors='coerce', infer_datetime_format=True)
                if pd.notna(dt):
                    return dt
            except Exception:
                pass
            # Try Excel serial date (days since 1899-12-30)
            try:
                if isinstance(val, (int, float)) and 20000 < val < 90000:
                    return datetime(1899, 12, 30) + timedelta(days=int(val))
            except Exception:
                pass
            # Try epoch timestamp (ms or s)
            try:
                if isinstance(val, (int, float)):
                    if val > 1e12:  # ms
                        return datetime.utcfromtimestamp(val / 1000)
                    elif val > 1e9:  # s
                        return datetime.utcfromtimestamp(val)
            except Exception:
                pass
            # Try common string formats
            for fmt in ("%d-%m-%Y", "%m/%d/%Y", "%Y/%m/%d", "%Y-%m-%d", "%d %b %Y", "%b %d, %Y"):
                try:
                    return datetime.strptime(str(val), fmt)
                except Exception:
                    continue
            return np.nan

        parsed = data.apply(parse_single)
        # Impute missing values
        if impute:
            if parsed.isnull().all():
                return parsed  # nothing to impute
            if impute_strategy == 'mode':
                mode_val = parsed.mode().iloc[0] if not parsed.mode().empty else None
                parsed = parsed.fillna(mode_val)
            elif impute_strategy == 'median':
                median_val = parsed.dropna().median() if not parsed.dropna().empty else None
                parsed = parsed.fillna(median_val)
            elif impute_strategy == 'min':
                min_val = parsed.min()
                parsed = parsed.fillna(min_val)
            elif impute_strategy == 'max':
                max_val = parsed.max()
                parsed = parsed.fillna(max_val)
        return parsed

    # ============================================================================
    # CONTACT INFORMATION TOOLS
    # ============================================================================
    
    def format_phone_numbers(self, data: pd.Series, **kwargs) -> pd.Series:
        """Format phone numbers into consistent format."""
        def format_phone(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).strip()
            digits = re.sub(r'\D', '', val_str)
            if len(digits) == 10:
                return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
            elif len(digits) == 11 and digits[0] == '1':
                return f"({digits[1:4]}) {digits[4:7]}-{digits[7:]}"
            elif len(digits) == 7:
                return f"{digits[:3]}-{digits[3:]}"
            return val_str
        
        return data.apply(format_phone)
    
    def validate_emails(self, data: pd.Series, **kwargs) -> pd.Series:
        """Validate email addresses and clean them."""
        def validate_email(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).lower().strip()
            pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            return val_str if re.match(pattern, val_str) else np.nan
        
        return data.apply(validate_email)
    
    def parse_addresses(self, data: pd.Series, **kwargs) -> pd.Series:
        """Parse and standardize address components."""
        # This is a simplified address parser
        def parse_address(val):
            if pd.isna(val) or not isinstance(val, str):
                return val
            # Basic address cleaning
            val = re.sub(r'\s+', ' ', val.strip())
            return val.title()
        
        return data.apply(parse_address)
    
    def parse_names(self, data: pd.Series, **kwargs) -> pd.Series:
        """Parse full names into first, middle, last components."""
        def parse_name(val):
            if pd.isna(val) or not isinstance(val, str):
                return val
            parts = val.strip().split()
            if len(parts) >= 2:
                return f"{parts[0]} {parts[-1]}"  # First and last name
            return val
        
        return data.apply(parse_name)
    
    # ============================================================================
    # CATEGORICAL DATA TOOLS
    # ============================================================================
    
    def standardize_categories(self, data: pd.Series, mapping: Dict[str, str] = None, **kwargs) -> pd.Series:
        """Standardize categorical values."""
        if mapping is None:
            # Default mappings for common categories
            mapping = {
                'm': 'Male', 'male': 'Male', 'man': 'Male', 'm': 'Male',
                'f': 'Female', 'female': 'Female', 'fem': 'Female', 'woman': 'Female',
                'other': 'Other', 'unspecified': 'Other', 'unknown': 'Other',
                'usa': 'United States', 'us': 'United States', 'uk': 'United Kingdom',
                'yes': True, 'true': True, 'no': False, 'false': False
            }
        
        def standardize(val):
            if pd.isna(val):
                return val
            val_str = str(val).lower().strip()
            return mapping.get(val_str, val)
        
        return data.apply(standardize)
    
    def encode_categories(self, data: pd.Series, **kwargs) -> pd.Series:
        """Encode categorical variables to numeric."""
        unique_vals = data.dropna().unique()
        encoding = {val: idx for idx, val in enumerate(unique_vals)}
        
        def encode(val):
            if pd.isna(val):
                return np.nan
            return encoding.get(val, np.nan)
        
        return data.apply(encode)
    
    def validate_categories(self, data: pd.Series, valid_categories: List[str] = None, **kwargs) -> pd.Series:
        """Validate categorical values against known lists."""
        if valid_categories is None:
            # Return original data if no valid categories provided
            return data
        
        valid_set = set(valid_categories)
        
        def validate(val):
            if pd.isna(val):
                return val
            return val if val in valid_set else np.nan
        
        return data.apply(validate)
    
    def merge_similar_categories(self, data: pd.Series, similarity_threshold: float = 0.8, **kwargs) -> pd.Series:
        """Merge similar categories based on similarity."""
        # This is a simplified implementation
        # In practice, you might use fuzzy string matching libraries
        return data
    
    # ============================================================================
    # DATA QUALITY TOOLS
    # ============================================================================
    
    def handle_missing_values(self, data: pd.Series, strategy: str = 'drop', **kwargs) -> pd.Series:
        """Handle missing values with various strategies."""
        if strategy == 'drop':
            return data.dropna()
        elif strategy == 'forward_fill':
            return data.fillna(method='ffill')
        elif strategy == 'backward_fill':
            return data.fillna(method='bfill')
        elif strategy == 'mean' and pd.api.types.is_numeric_dtype(data):
            return data.fillna(data.mean())
        elif strategy == 'median' and pd.api.types.is_numeric_dtype(data):
            return data.fillna(data.median())
        elif strategy == 'mode':
            mode_val = data.mode()
            return data.fillna(mode_val[0] if len(mode_val) > 0 else np.nan)
        else:
            return data
    
    def detect_duplicates(self, data: pd.Series, **kwargs) -> pd.Series:
        """Detect and handle duplicate records."""
        if isinstance(data, pd.DataFrame):
            # Handle dataframe input
            data['duplicate_flag'] = data.duplicated()
            return data
        else:
            # Handle series input
            def mark_duplicate(val, idx):
                return 'DUPLICATE' if data.duplicated().iloc[idx] else val
            
            return pd.Series([mark_duplicate(val, idx) for idx, val in enumerate(data)], index=data.index)
    
    def convert_data_types(self, data: pd.Series, target_type: str, **kwargs) -> pd.Series:
        """Convert data types safely."""
        try:
            if target_type == 'numeric':
                return pd.to_numeric(data, errors='coerce')
            elif target_type == 'datetime':
                return pd.to_datetime(data, errors='coerce')
            elif target_type == 'string':
                return data.astype(str)
            elif target_type == 'category':
                return data.astype('category')
            else:
                return data
        except Exception as e:
            logger.warning(f"Could not convert to {target_type}: {str(e)}")
            return data
    
    def check_data_consistency(self, data: pd.Series, **kwargs) -> pd.Series:
        """Check for logical consistency in data."""
        # This is a placeholder for more complex consistency checks
        return data
    
    # ============================================================================
    # ADVANCED PROCESSING TOOLS
    # ============================================================================
    
    def standardize_geographic_data(self, data: pd.Series, **kwargs) -> pd.Series:
        """Standardize country, state, city names."""
        geographic_mapping = {
            'usa': 'United States', 'us': 'United States', 'united states': 'United States',
            'uk': 'United Kingdom', 'united kingdom': 'United Kingdom', 'england': 'United Kingdom',
            'canda': 'Canada', 'canada': 'Canada'
        }
        
        def standardize_geo(val):
            if pd.isna(val):
                return val
            val_str = str(val).lower().strip()
            return geographic_mapping.get(val_str, val.title())
        
        return data.apply(standardize_geo)
    
    def validate_business_logic(self, data: pd.Series, rules: Dict[str, Any], **kwargs) -> pd.Series:
        """Validate data against business rules."""
        # This is a placeholder for business rule validation
        return data
    
    def enrich_data(self, data: pd.Series, enrichment_type: str, **kwargs) -> pd.Series:
        """Enrich data with additional information."""
        # This is a placeholder for data enrichment
        return data
    
    def aggregate_data(self, data: pd.Series, aggregation_type: str, **kwargs) -> pd.Series:
        """Aggregate data at different levels."""
        # This is a placeholder for data aggregation
        return data

    def semantic_value_mapper(self, data: pd.Series, mapping: dict = None, **kwargs) -> pd.Series:
        """Map semantic values (e.g., 'Excellent'->5, 'Bad'->0) for ratings/categories."""
        import pandas as pd
        import numpy as np
        # Default mapping for common rating/category words
        default_mapping = {
            'excellent': 5,
            'very good': 4,
            'nice': 4,
            'good': 3,
            'average': 3,
            'ok': 2,
            'fair': 2,
            'poor': 1,
            'bad': 0,
            'terrible': 0,
            'worst': 0,
            'best': 5,
            'neutral': 3,
            'satisfactory': 3,
            'unsatisfactory': 1,
            'pass': 1,
            'fail': 0
        }
        if mapping is not None:
            value_map = {**default_mapping, **mapping}
        else:
            value_map = default_mapping

        def map_value(val):
            if pd.isna(val):
                return np.nan
            val_str = str(val).strip().lower()
            # Try direct mapping
            if val_str in value_map:
                return value_map[val_str]
            # Try to extract number if present
            try:
                return float(val)
            except Exception:
                return val

        return data.apply(map_value)

    def derived_column_filler(self, data: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Intelligently fill missing derived columns based on common patterns."""
        import pandas as pd
        import numpy as np
        from datetime import datetime
        
        result = data.copy()
        filled_columns = []
        
        # Get column names (case-insensitive matching)
        columns_lower = {col.lower(): col for col in data.columns}
        
        # Pattern 1: Total = Price × Quantity
        if ('price' in columns_lower and 'quantity' in columns_lower and 
            'total' in columns_lower):
            price_col = columns_lower['price']
            qty_col = columns_lower['quantity']
            total_col = columns_lower['total']
            
            # Fill missing totals
            mask = result[total_col].isna() & result[price_col].notna() & result[qty_col].notna()
            if mask.any():
                result.loc[mask, total_col] = (
                    pd.to_numeric(result.loc[mask, price_col], errors='coerce') * 
                    pd.to_numeric(result.loc[mask, qty_col], errors='coerce')
                )
                filled_columns.append(f"{total_col} = {price_col} × {qty_col}")
        
        # Pattern 2: Full Name = First Name + Last Name
        if ('first' in columns_lower and 'last' in columns_lower and 
            'full' in columns_lower):
            first_col = columns_lower['first']
            last_col = columns_lower['last']
            full_col = columns_lower['full']
            
            # Fill missing full names
            mask = result[full_col].isna() & result[first_col].notna() & result[last_col].notna()
            if mask.any():
                result.loc[mask, full_col] = (
                    result.loc[mask, first_col].astype(str) + ' ' + 
                    result.loc[mask, last_col].astype(str)
                ).str.strip()
                filled_columns.append(f"{full_col} = {first_col} + {last_col}")
        
        # Pattern 3: Age = Current Year - Birth Year
        if ('birth' in columns_lower and 'age' in columns_lower):
            birth_col = columns_lower['birth']
            age_col = columns_lower['age']
            
            # Fill missing ages
            mask = result[age_col].isna() & result[birth_col].notna()
            if mask.any():
                try:
                    # Try to parse birth dates
                    birth_dates = pd.to_datetime(result.loc[mask, birth_col], errors='coerce')
                    current_year = datetime.now().year
                    calculated_ages = current_year - birth_dates.dt.year
                    result.loc[mask, age_col] = calculated_ages
                    filled_columns.append(f"{age_col} = Current Year - {birth_col}")
                except Exception:
                    pass
        
        # Pattern 4: BMI = Weight / (Height²)
        if ('weight' in columns_lower and 'height' in columns_lower and 
            'bmi' in columns_lower):
            weight_col = columns_lower['weight']
            height_col = columns_lower['height']
            bmi_col = columns_lower['bmi']
            
            # Fill missing BMI
            mask = result[bmi_col].isna() & result[weight_col].notna() & result[height_col].notna()
            if mask.any():
                weight_vals = pd.to_numeric(result.loc[mask, weight_col], errors='coerce')
                height_vals = pd.to_numeric(result.loc[mask, height_col], errors='coerce')
                # Assume height is in meters, weight in kg
                bmi_calc = weight_vals / (height_vals ** 2)
                result.loc[mask, bmi_col] = bmi_calc
                filled_columns.append(f"{bmi_col} = {weight_col} / ({height_col}²)")
        
        # Pattern 5: Discount Amount = Price × Discount %
        if ('price' in columns_lower and 'discount' in columns_lower and 
            'discount_amount' in columns_lower):
            price_col = columns_lower['price']
            discount_col = columns_lower['discount']
            discount_amt_col = columns_lower['discount_amount']
            
            # Fill missing discount amounts
            mask = result[discount_amt_col].isna() & result[price_col].notna() & result[discount_col].notna()
            if mask.any():
                price_vals = pd.to_numeric(result.loc[mask, price_col], errors='coerce')
                discount_vals = pd.to_numeric(result.loc[mask, discount_col], errors='coerce') / 100
                result.loc[mask, discount_amt_col] = price_vals * discount_vals
                filled_columns.append(f"{discount_amt_col} = {price_col} × {discount_col}%")
        
        # Pattern 6: Net Price = Price - Discount Amount
        if ('price' in columns_lower and 'discount_amount' in columns_lower and 
            'net_price' in columns_lower):
            price_col = columns_lower['price']
            discount_amt_col = columns_lower['discount_amount']
            net_price_col = columns_lower['net_price']
            
            # Fill missing net prices
            mask = result[net_price_col].isna() & result[price_col].notna() & result[discount_amt_col].notna()
            if mask.any():
                price_vals = pd.to_numeric(result.loc[mask, price_col], errors='coerce')
                discount_vals = pd.to_numeric(result.loc[mask, discount_amt_col], errors='coerce')
                result.loc[mask, net_price_col] = price_vals - discount_vals
                filled_columns.append(f"{net_price_col} = {price_col} - {discount_amt_col}")
        
        # Pattern 7: Email = Username + @ + Domain
        if ('username' in columns_lower and 'domain' in columns_lower and 
            'email' in columns_lower):
            username_col = columns_lower['username']
            domain_col = columns_lower['domain']
            email_col = columns_lower['email']
            
            # Fill missing emails
            mask = result[email_col].isna() & result[username_col].notna() & result[domain_col].notna()
            if mask.any():
                result.loc[mask, email_col] = (
                    result.loc[mask, username_col].astype(str) + '@' + 
                    result.loc[mask, domain_col].astype(str)
                )
                filled_columns.append(f"{email_col} = {username_col}@{domain_col}")
        
        # Log what was filled
        if filled_columns:
            print(f"🔧 Filled derived columns: {', '.join(filled_columns)}")
        
        return result 