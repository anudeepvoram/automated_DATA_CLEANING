import os
from groq import Groq
import streamlit as st

class APIValidator:
    """Validate API keys and test connectivity to external services."""
    
    def __init__(self):
        self.groq_client = None
    
    def validate_groq_api(self, api_key=None):
        """Validate Groq API key and test connectivity."""
        try:
            if not api_key:
                # Support Streamlit Cloud secrets first, then env var
                try:
                    api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
                except Exception:
                    api_key = os.getenv("GROQ_API_KEY")
            
            if not api_key:
                return {
                    "valid": False,
                    "error": "No API key provided",
                    "message": "Please provide a Groq API key"
                }
            
            # Initialize client
            client = Groq(api_key=api_key)
            
            # Test with a simple request
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Say 'API test successful' if you can read this."}
                ],
                max_tokens=10,
                temperature=0
            )
            
            if response and response.choices and response.choices[0].message.content:
                self.groq_client = client
                return {
                    "valid": True,
                    "message": "Groq API key is working correctly",
                    "model": "llama-3.3-70b-versatile",
                    "response": response.choices[0].message.content.strip()
                }
            else:
                return {
                    "valid": False,
                    "error": "Empty response from API",
                    "message": "API responded but returned empty content"
                }
        
        except Exception as e:
            error_msg = str(e)
            if "401" in error_msg or "authentication" in error_msg.lower():
                return {
                    "valid": False,
                    "error": "Authentication failed",
                    "message": "Invalid API key. Please check your Groq API key."
                }
            elif "quota" in error_msg.lower() or "limit" in error_msg.lower():
                return {
                    "valid": False,
                    "error": "Quota exceeded",
                    "message": "API quota exceeded. Please check your Groq account limits."
                }
            elif "network" in error_msg.lower() or "connection" in error_msg.lower():
                return {
                    "valid": False,
                    "error": "Network error",
                    "message": "Unable to connect to Groq API. Please check your internet connection."
                }
            else:
                return {
                    "valid": False,
                    "error": f"API Error: {error_msg}",
                    "message": "Failed to validate API key. Please try again."
                }
    
    def validate_huggingface_token(self, token=None):
        """Validate Hugging Face token."""
        try:
            if not token:
                try:
                    token = st.secrets.get("HF_TOKEN") or st.secrets.get("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or os.getenv("hf_token")
                except Exception:
                    token = os.getenv("HUGGINGFACE_TOKEN")
            
            if not token:
                return {
                    "valid": False,
                    "error": "No token provided",
                    "message": "Please provide a Hugging Face token"
                }
            
            # Simple validation - check token format
            if not token.startswith("hf_"):
                return {
                    "valid": False,
                    "error": "Invalid token format",
                    "message": "Hugging Face tokens should start with 'hf_'"
                }
            
            # For now, just validate format since we're not actively using HF API
            return {
                "valid": True,
                "message": "Hugging Face token format is valid",
                "note": "Token format validated (not actively tested as HF API not in use)"
            }
        
        except Exception as e:
            return {
                "valid": False,
                "error": str(e),
                "message": "Failed to validate Hugging Face token"
            }
    
    def get_api_status_summary(self):
        """Get summary of all API statuses."""
        groq_status = self.validate_groq_api()
        hf_status = self.validate_huggingface_token()
        
        return {
            "groq": groq_status,
            "huggingface": hf_status,
            "overall_status": groq_status["valid"]  # Groq is critical for functionality
        }

def display_api_status_widget():
    """Display API status widget in Streamlit."""
    validator = APIValidator()
    
    with st.expander("🔑 API Key Status", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Groq API")
            if st.button("Test Groq API", key="test_groq"):
                with st.spinner("Testing Groq API..."):
                    result = validator.validate_groq_api()
                    
                    if result["valid"]:
                        st.success(f"✅ {result['message']}")
                        st.info(f"Model: {result.get('model', 'N/A')}")
                        if result.get('response'):
                            st.text(f"Test response: {result['response']}")
                    else:
                        st.error(f"❌ {result['message']}")
                        st.error(f"Error: {result.get('error', 'Unknown error')}")
        
        with col2:
            st.subheader("Hugging Face")
            if st.button("Test HF Token", key="test_hf"):
                with st.spinner("Testing Hugging Face token..."):
                    result = validator.validate_huggingface_token()
                    
                    if result["valid"]:
                        st.success(f"✅ {result['message']}")
                        if result.get('note'):
                            st.info(result['note'])
                    else:
                        st.error(f"❌ {result['message']}")
                        st.error(f"Error: {result.get('error', 'Unknown error')}")
        
        # Quick status indicators
        st.subheader("Current Status")
        status = validator.get_api_status_summary()
        
        if status["groq"]["valid"]:
            st.success("🟢 Groq API: Connected")
        else:
            st.error("🔴 Groq API: Not connected")
        
        if status["huggingface"]["valid"]:
            st.success("🟢 Hugging Face: Token valid")
        else:
            st.warning("🟡 Hugging Face: Token not validated")
        
        # Overall system status
        if status["overall_status"]:
            st.success("✅ System ready for AI-powered data analysis")
        else:
            st.error("❌ AI features unavailable - please configure Groq API key")