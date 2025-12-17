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
import json
import logging
from typing import Dict, Any, List, Optional, Union
import pandas as pd
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class LLMProvider(Enum):
    """Available LLM providers."""
    GROQ = "groq"
    GEMINI = "gemini"
    HUGGINGFACE = "huggingface"

@dataclass
class LLMRequest:
    """Container for LLM request details."""
    prompt: str
    provider: LLMProvider
    max_tokens: int = 500
    temperature: float = 0.1
    priority: int = 1  # 1=high, 2=medium, 3=low

@dataclass
class LLMResponse:
    """Container for LLM response."""
    content: str
    provider: LLMProvider
    tokens_used: int
    cost_estimate: float
    success: bool
    error: Optional[str] = None

class SmartLLMHandler:
    """Smart LLM handler that optimizes token usage and provides fallbacks."""
    
    def __init__(self):
        self.providers = {}
        self.request_history = []
        self.token_usage = {}
        self.setup_providers()
        
    def setup_providers(self):
        """Setup available LLM providers."""
        # Setup Groq
        groq_key = _get_secret("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
        if groq_key:
            try:
                from groq import Groq
                self.providers[LLMProvider.GROQ] = {
                    'client': Groq(api_key=groq_key),
                    'model': 'llama-3.3-70b-versatile',
                    'available': True,
                    'cost_per_1k_tokens': 0.0001  # Approximate cost
                }
            except ImportError:
                logger.warning("Groq not available - package not installed")
        
        # Setup Gemini
        gemini_key = _get_secret("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY")
        if gemini_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=gemini_key)
                self.providers[LLMProvider.GEMINI] = {
                    'client': genai,
                    'model': 'gemini-1.5-flash',
                    'available': True,
                    'cost_per_1k_tokens': 0.000075  # Approximate cost
                }
            except ImportError:
                logger.warning("Gemini not available - package not installed")
        
        # Setup Hugging Face (support HF_TOKEN or HUGGINGFACE_TOKEN)
        hf_key = _get_secret("HF_TOKEN") or _get_secret("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("hf_token")
        if hf_key:
            try:
                from huggingface_hub import InferenceClient
                self.providers[LLMProvider.HUGGINGFACE] = {
                    'client': InferenceClient(token=hf_key),
                    'model': 'microsoft/Phi-3.5-mini-instruct',
                    'available': True,
                    'cost_per_1k_tokens': 0.00005  # Approximate cost
                }
            except ImportError:
                logger.warning("Hugging Face not available - package not installed")
    
    def query(self, prompt: str, provider: Optional[LLMProvider] = None, 
              max_tokens: int = 500, temperature: float = 0.1) -> LLMResponse:
        """Query LLM with smart provider selection and fallback."""
        
        # Create request
        request = LLMRequest(
            prompt=prompt,
            provider=provider or self._select_best_provider(),
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        # Try primary provider
        try:
            response = self._query_provider(request)
            if response.success:
                self._log_request(request, response)
                return response
        except Exception as e:
            logger.warning(f"Primary provider {request.provider.value} failed: {e}")
        
        # Try fallback providers
        fallback_providers = [p for p in LLMProvider if p != request.provider and self.providers.get(p, {}).get('available', False)]
        
        for fallback_provider in fallback_providers:
            try:
                request.provider = fallback_provider
                response = self._query_provider(request)
                if response.success:
                    logger.info(f"Used fallback provider: {fallback_provider.value}")
                    self._log_request(request, response)
                    return response
            except Exception as e:
                logger.warning(f"Fallback provider {fallback_provider.value} failed: {e}")
        
        # All providers failed
        return LLMResponse(
            content="",
            provider=request.provider,
            tokens_used=0,
            cost_estimate=0.0,
            success=False,
            error="All LLM providers failed"
        )
    
    def _select_best_provider(self) -> LLMProvider:
        """Select the best available provider based on cost and availability."""
        available_providers = [p for p in LLMProvider if self.providers.get(p, {}).get('available', False)]
        
        if not available_providers:
            raise ValueError("No LLM providers available")
        
        # Select provider with lowest cost
        best_provider = min(available_providers, 
                           key=lambda p: self.providers[p]['cost_per_1k_tokens'])
        
        return best_provider
    
    def _query_provider(self, request: LLMRequest) -> LLMResponse:
        """Query a specific provider."""
        provider_info = self.providers.get(request.provider)
        if not provider_info or not provider_info['available']:
            raise ValueError(f"Provider {request.provider.value} not available")
        
        if request.provider == LLMProvider.GROQ:
            return self._query_groq(request, provider_info)
        elif request.provider == LLMProvider.GEMINI:
            return self._query_gemini(request, provider_info)
        elif request.provider == LLMProvider.HUGGINGFACE:
            return self._query_huggingface(request, provider_info)
        else:
            raise ValueError(f"Unknown provider: {request.provider}")
    
    def _query_groq(self, request: LLMRequest, provider_info: Dict[str, Any]) -> LLMResponse:
        """Query Groq API."""
        try:
            response = provider_info['client'].chat.completions.create(
                model=provider_info['model'],
                messages=[
                    {"role": "system", "content": "You are a data analysis expert. Provide concise, accurate responses."},
                    {"role": "user", "content": request.prompt}
                ],
                max_tokens=request.max_tokens,
                temperature=request.temperature
            )
            
            content = response.choices[0].message.content
            tokens_used = response.usage.total_tokens if hasattr(response, 'usage') else len(request.prompt.split()) * 1.3
            
            return LLMResponse(
                content=content,
                provider=request.provider,
                tokens_used=int(tokens_used),
                cost_estimate=(tokens_used / 1000) * provider_info['cost_per_1k_tokens'],
                success=True
            )
        
        except Exception as e:
            return LLMResponse(
                content="",
                provider=request.provider,
                tokens_used=0,
                cost_estimate=0.0,
                success=False,
                error=str(e)
            )
    
    def _query_gemini(self, request: LLMRequest, provider_info: Dict[str, Any]) -> LLMResponse:
        """Query Gemini API."""
        try:
            model = provider_info['client'].GenerativeModel(provider_info['model'])
            response = model.generate_content(
                request.prompt,
                generation_config={
                    'max_output_tokens': request.max_tokens,
                    'temperature': request.temperature
                }
            )
            
            content = response.text
            tokens_used = len(request.prompt.split()) * 1.3  # Approximate
            
            return LLMResponse(
                content=content,
                provider=request.provider,
                tokens_used=int(tokens_used),
                cost_estimate=(tokens_used / 1000) * provider_info['cost_per_1k_tokens'],
                success=True
            )
        
        except Exception as e:
            return LLMResponse(
                content="",
                provider=request.provider,
                tokens_used=0,
                cost_estimate=0.0,
                success=False,
                error=str(e)
            )
    
    def _query_huggingface(self, request: LLMRequest, provider_info: Dict[str, Any]) -> LLMResponse:
        """Query Hugging Face API."""
        try:
            response = provider_info['client'].text_generation(
                request.prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                model=provider_info['model']
            )
            
            content = response.strip()
            tokens_used = len(request.prompt.split()) * 1.3  # Approximate
            
            return LLMResponse(
                content=content,
                provider=request.provider,
                tokens_used=int(tokens_used),
                cost_estimate=(tokens_used / 1000) * provider_info['cost_per_1k_tokens'],
                success=True
            )
        
        except Exception as e:
            return LLMResponse(
                content="",
                provider=request.provider,
                tokens_used=0,
                cost_estimate=0.0,
                success=False,
                error=str(e)
            )
    
    def _log_request(self, request: LLMRequest, response: LLMResponse):
        """Log request and response for monitoring."""
        self.request_history.append({
            'timestamp': pd.Timestamp.now(),
            'provider': request.provider.value,
            'prompt_length': len(request.prompt),
            'tokens_used': response.tokens_used,
            'cost_estimate': response.cost_estimate,
            'success': response.success
        })
        
        # Update token usage
        if request.provider.value not in self.token_usage:
            self.token_usage[request.provider.value] = 0
        self.token_usage[request.provider.value] += response.tokens_used
    
    def optimize_prompt(self, prompt: str, data_preview: str = "") -> str:
        """Optimize prompt to reduce token usage."""
        # Remove unnecessary whitespace
        prompt = " ".join(prompt.split())
        
        # Truncate data preview if too long
        if len(data_preview) > 1000:
            data_preview = data_preview[:1000] + "..."
        
        # Use concise language
        prompt = prompt.replace("Please provide a detailed analysis", "Analyze")
        prompt = prompt.replace("comprehensive", "complete")
        prompt = prompt.replace("thoroughly", "")
        
        return prompt
    
    def create_efficient_prompt(self, task: str, data_info: Dict[str, Any], 
                               analysis_type: str = "general") -> str:
        """Create an efficient prompt for specific tasks."""
        
        # Base prompts for different analysis types
        base_prompts = {
            "semantic": "Analyze dataset context and column meanings:",
            "cleaning": "Suggest data cleaning strategies:",
            "validation": "Identify data validation rules:",
            "patterns": "Detect data patterns and anomalies:",
            "general": "Analyze this dataset:"
        }
        
        base_prompt = base_prompts.get(analysis_type, base_prompts["general"])
        
        # Create efficient data summary
        data_summary = f"""
Shape: {data_info.get('shape', 'Unknown')}
Columns: {', '.join(data_info.get('columns', [])[:10])}{'...' if len(data_info.get('columns', [])) > 10 else ''}
Missing: {data_info.get('missing_percentage', 0):.1f}%
"""
        
        # Combine into efficient prompt
        prompt = f"{base_prompt}\n{data_summary}\n{task}"
        
        return self.optimize_prompt(prompt)
    
    def get_usage_stats(self) -> Dict[str, Any]:
        """Get usage statistics."""
        total_requests = len(self.request_history)
        successful_requests = len([r for r in self.request_history if r['success']])
        total_tokens = sum(r['tokens_used'] for r in self.request_history)
        total_cost = sum(r['cost_estimate'] for r in self.request_history)
        
        provider_stats = {}
        for provider in LLMProvider:
            provider_requests = [r for r in self.request_history if r['provider'] == provider.value]
            if provider_requests:
                provider_stats[provider.value] = {
                    'requests': len(provider_requests),
                    'tokens': sum(r['tokens_used'] for r in provider_requests),
                    'cost': sum(r['cost_estimate'] for r in provider_requests),
                    'success_rate': len([r for r in provider_requests if r['success']]) / len(provider_requests)
                }
        
        return {
            'total_requests': total_requests,
            'successful_requests': successful_requests,
            'success_rate': successful_requests / total_requests if total_requests > 0 else 0,
            'total_tokens': total_tokens,
            'total_cost': total_cost,
            'provider_stats': provider_stats
        }
    
    def should_use_llm(self, task_complexity: str, data_size: int, 
                      traditional_confidence: float) -> bool:
        """Determine if LLM should be used based on various factors."""
        
        # Don't use LLM if traditional methods are very confident
        if traditional_confidence > 0.9:
            return False
        
        # Don't use LLM for very simple tasks
        if task_complexity == "simple":
            return False
        
        # Don't use LLM for very large datasets (token limits)
        if data_size > 10000:
            return False
        
        # Use LLM for complex tasks with medium-sized data
        if task_complexity in ["complex", "semantic"] and 100 <= data_size <= 1000:
            return True
        
        # Use LLM for medium complexity tasks with small data
        if task_complexity == "medium" and data_size <= 500:
            return True
        
        return False
    
    def batch_queries(self, queries: List[LLMRequest]) -> List[LLMResponse]:
        """Process multiple queries efficiently."""
        responses = []
        
        # Sort by priority
        queries.sort(key=lambda q: q.priority)
        
        for query in queries:
            try:
                response = self._query_provider(query)
                responses.append(response)
                
                # Add delay between requests to avoid rate limits
                import time
                time.sleep(0.1)
                
            except Exception as e:
                responses.append(LLMResponse(
                    content="",
                    provider=query.provider,
                    tokens_used=0,
                    cost_estimate=0.0,
                    success=False,
                    error=str(e)
                ))
        
        return responses 

    def get_llm_plan(self, prompt: str) -> str:
        """Get a JSON cleaning plan from the LLM given a prompt."""
        response = self.query(prompt, max_tokens=1000, temperature=0.1)
        if response.success and response.content:
            return response.content
        else:
            logger.error(f"LLM plan request failed: {response.error}")
            return "[]" 