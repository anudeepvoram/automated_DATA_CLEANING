import pandas as pd
import json
import os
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
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Try to import different AI providers
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    from huggingface_hub import InferenceClient
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

class MultiAIAnalyzer:
    """Multi-AI provider analyzer for data cleaning and analysis."""
    
    def __init__(self):
        self.providers = {}
        self.setup_providers()
    
    def setup_providers(self):
        """Setup available AI providers."""
        # Setup Gemini
        if GEMINI_AVAILABLE:
            gemini_key = _get_secret("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
            if gemini_key:
                try:
                    genai.configure(api_key=gemini_key)
                    self.providers['gemini'] = {
                        'client': genai,
                        'model': 'gemini-1.5-flash',
                        'available': True
                    }
                except Exception as e:
                    print(f"Warning: Gemini setup failed: {e}")
        
        # Setup Hugging Face
        if HF_AVAILABLE:
            hf_key = _get_secret("HF_TOKEN") or _get_secret("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("hf_token")
            if hf_key:
                try:
                    self.providers['huggingface'] = {
                        'client': InferenceClient(token=hf_key),
                        'model': 'microsoft/Phi-3.5-mini-instruct',
                        'available': True
                    }
                except Exception as e:
                    print(f"Warning: HuggingFace setup failed: {e}")
        
        # Setup Groq
        if GROQ_AVAILABLE:
            groq_key = _get_secret("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
            if groq_key:
                try:
                    self.providers['groq'] = {
                        'client': Groq(api_key=groq_key),
                        'model': 'llama-3.3-70b-versatile',
                        'available': True
                    }
                except Exception as e:
                    print(f"Warning: Groq setup failed: {e}")
    
    def get_available_providers(self) -> Dict[str, bool]:
        """Get list of available AI providers."""
        return {
            'gemini': self.providers.get('gemini', {}).get('available', False),
            'huggingface': self.providers.get('huggingface', {}).get('available', False),
            'groq': self.providers.get('groq', {}).get('available', False)
        }
    
    def analyze_dataset_with_ai(self, data: pd.DataFrame, provider: str = 'auto') -> Dict[str, Any]:
        """Analyze dataset using specified AI provider."""
        if provider == 'auto':
            # Use first available provider
            available = [k for k, v in self.providers.items() if v.get('available', False)]
            provider = available[0] if available else None
        
        if not provider or provider not in self.providers:
            return {
                'status': 'error',
                'error': f"Provider {provider} not available. Available: {list(self.providers.keys())}",
                'provider': provider
            }
        
        # Prepare dataset preview
        dataset_preview = self._prepare_dataset_preview(data)
        
        # Generate analysis prompt
        prompt = self._generate_analysis_prompt(dataset_preview)
        
        # Get AI response
        try:
            if provider == 'gemini':
                return self._query_gemini(prompt)
            elif provider == 'huggingface':
                return self._query_huggingface(prompt)
            elif provider == 'groq':
                return self._query_groq(prompt)
            else:
                return {
                    'status': 'error',
                    'error': f"Unknown provider: {provider}",
                    'provider': provider
                }
        except Exception as e:
            return {
                'status': 'error',
                'error': f"Error with {provider}: {str(e)}",
                'provider': provider
            }
    
    def _prepare_dataset_preview(self, data: pd.DataFrame) -> str:
        """Prepare a preview of the dataset for AI analysis."""
        try:
            # Sample data for preview (avoid token limits)
            sample_size = min(20, len(data))
            preview_data = data.sample(sample_size, random_state=42)
            
            # Create a comprehensive preview
            preview = f"""
Dataset Shape: {data.shape}
Columns: {list(data.columns)}
Data Types: {data.dtypes.to_dict()}

Sample Data:
{preview_data.to_string(index=False)}

Missing Values Summary:
{data.isnull().sum().to_dict()}

Basic Statistics:
{data.describe().to_string()}
"""
            return preview
        except Exception as e:
            return f"Error preparing dataset preview: {str(e)}"
    
    def _generate_analysis_prompt(self, dataset_preview: str) -> str:
        """Generate a comprehensive analysis prompt."""
        return f"""
You are a data scientist. Given the dataset preview below, generate a Python script that performs comprehensive data analysis:

1. Load the dataset into a pandas DataFrame
2. Print the total number of rows and columns
3. Identify columns with missing values and show their counts
4. Show rows with missing values
5. Detect data inconsistencies (mixed types, impossible values, formatting issues)
6. Identify outliers in numeric columns using IQR method
7. Show duplicate rows if any
8. Provide data quality metrics
9. Suggest cleaning strategies

Dataset preview:
{dataset_preview}

Generate only the Python code. Do not include explanations.
"""
    
    def _query_gemini(self, prompt: str) -> Dict[str, Any]:
        """Query Gemini API."""
        try:
            model = genai.GenerativeModel(self.providers['gemini']['model'])
            response = model.generate_content(prompt)
            return {
                'provider': 'gemini',
                'code': response.text.strip(),
                'status': 'success'
            }
        except Exception as e:
            return {
                'provider': 'gemini',
                'error': str(e),
                'status': 'error'
            }
    
    def _query_huggingface(self, prompt: str) -> Dict[str, Any]:
        """Query Hugging Face API."""
        try:
            client = self.providers['huggingface']['client']
            response = client.text_generation(
                prompt, 
                max_new_tokens=500,
                model=self.providers['huggingface']['model']
            )
            return {
                'provider': 'huggingface',
                'code': response.strip(),
                'status': 'success'
            }
        except Exception as e:
            return {
                'provider': 'huggingface',
                'error': str(e),
                'status': 'error'
            }
    
    def _query_groq(self, prompt: str) -> Dict[str, Any]:
        """Query Groq API."""
        try:
            client = self.providers['groq']['client']
            response = client.chat.completions.create(
                model=self.providers['groq']['model'],
                messages=[
                    {"role": "system", "content": "You are a data scientist. Generate only Python code for data analysis."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=1000
            )
            return {
                'provider': 'groq',
                'code': response.choices[0].message.content.strip(),
                'status': 'success'
            }
        except Exception as e:
            return {
                'provider': 'groq',
                'error': str(e),
                'status': 'error'
            }
    
    def execute_generated_code(self, code: str, data: pd.DataFrame) -> Dict[str, Any]:
        """Safely execute AI-generated code."""
        try:
            # Create a safe execution environment
            safe_globals = {
                'pd': pd,
                'df': data.copy(),  # Use copy to avoid modifying original
                'print': print,
                'len': len,
                'sum': sum,
                'min': min,
                'max': max,
                'range': range,
                'list': list,
                'dict': dict,
                'str': str,
                'int': int,
                'float': float,
                'bool': bool
            }
            
            # Execute the code
            exec(code, safe_globals)
            
            return {
                'status': 'success',
                'message': 'Code executed successfully',
                'output': 'Check console for results'
            }
        
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'message': 'Code execution failed'
            }
    
    def generate_cleaning_suggestions(self, data: pd.DataFrame, provider: str = 'auto') -> Dict[str, Any]:
        """Generate data cleaning suggestions using AI."""
        if provider == 'auto':
            available = [k for k, v in self.providers.items() if v.get('available', False)]
            provider = available[0] if available else None
        
        if not provider or provider not in self.providers:
            return {
                'status': 'error',
                'error': f"Provider {provider} not available. Available: {list(self.providers.keys())}",
                'provider': provider
            }
        
        try:
            dataset_preview = self._prepare_dataset_preview(data)
            
            prompt = f"""
You are a data cleaning expert. Analyze this dataset and provide specific cleaning recommendations:

Dataset preview:
{dataset_preview}

Provide recommendations for:
1. Missing value handling strategies
2. Outlier treatment methods
3. Data type conversions needed
4. Duplicate removal strategies
5. Data validation rules
6. Specific cleaning operations to perform

Format your response as a JSON object with these keys:
- missing_value_strategy
- outlier_strategy  
- data_type_conversions
- duplicate_strategy
- validation_rules
- cleaning_operations
"""
            
            if provider == 'gemini':
                return self._query_gemini(prompt)
            elif provider == 'huggingface':
                return self._query_huggingface(prompt)
            elif provider == 'groq':
                return self._query_groq(prompt)
            else:
                return {
                    'status': 'error',
                    'error': f"Unknown provider: {provider}",
                    'provider': provider
                }
        except Exception as e:
            return {
                'status': 'error',
                'error': f"Error generating cleaning suggestions: {str(e)}",
                'provider': provider
            } 