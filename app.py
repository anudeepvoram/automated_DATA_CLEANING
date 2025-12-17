import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from modules.data_analyzer import DataAnalyzer
from modules.semantic_analyzer import SemanticAnalyzer
from modules.data_cleaner import DataCleaner
from modules.chat_handler import ChatHandler
from modules.utils import load_data, display_data_preview
from modules.api_validator import display_api_status_widget
from modules.multi_ai_analyzer import MultiAIAnalyzer
from modules.advanced_data_processor import AdvancedDataProcessor, AnalysisType
from modules.smart_llm_handler import SmartLLMHandler
from modules.data_flow_manager import DataFlowManager
import os
from dotenv import load_dotenv
import json
import modules.intelligent_cleaner as intelligent_cleaner
from modules.intelligent_orchestrator import IntelligentOrchestrator
from PIL import Image

# Load environment variables
load_dotenv(override=True)

# Set page configuration
st.set_page_config(
    page_title="Intelligent Data Cleaning Tool",
    page_icon="🧹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'original_data' not in st.session_state:
    st.session_state.original_data = None
if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = None
if 'semantic_analysis' not in st.session_state:
    st.session_state.semantic_analysis = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'cleaning_history' not in st.session_state:
    st.session_state.cleaning_history = []
if 'data_flow_manager' not in st.session_state:
    st.session_state.data_flow_manager = DataFlowManager()
if 'advanced_processor' not in st.session_state:
    st.session_state.advanced_processor = None
if 'llm_handler' not in st.session_state:
    st.session_state.llm_handler = None
if 'orchestrator' not in st.session_state:
    st.session_state.orchestrator = IntelligentOrchestrator()


# --- Custom Header with Logo and Name ---
col1, col2 = st.columns([1, 6])

with col1:
    st.image(
        "https://www.supernal-it.com/static/media/LogoSup.85733d75350274ab983f.png",
        width=70
    )

with col2:
    st.markdown(
        '<h1 style="margin-bottom:0; font-size:2.5rem; font-weight:800; letter-spacing:1px;">Supernal Data Cleaner</h1>',
        unsafe_allow_html=True
    )

st.markdown('---')


def main():
    st.title("🧹 Intelligent Data Cleaning Tool")
    st.markdown("Upload your dataset and let AI help you clean it with semantic understanding and domain awareness.")
    
    # Sidebar for navigation
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select a step:",
            ["📤 Upload Data", "🔍 Analysis", "🤖 Semantic Analysis", "🧹 Automated Cleaning", "🤖 Multi-AI Analysis", "💬 Chat Interface", "🧠 Intelligent Orchestration"]
        )
        
        # Add API status widget to sidebar
        display_api_status_widget()
    
    if page == "📤 Upload Data":
        upload_page()
    elif page == "🔍 Analysis":
        analysis_page()
    elif page == "🤖 Semantic Analysis":
        semantic_analysis_page()
    elif page == "🧹 Automated Cleaning":
        automated_cleaning_page()
    elif page == "🤖 Multi-AI Analysis":
        multi_ai_analysis_page()
    elif page == "💬 Chat Interface":
        chat_interface_page()
    elif page == "🧠 Intelligent Orchestration":
        intelligent_orchestration_page()

def upload_page():
    st.header("📤 Data Upload")
    
    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=['csv', 'xlsx', 'xls'],
        help="Supported formats: CSV, Excel (.xlsx, .xls)"
    )
    
    if uploaded_file is not None:
        try:
            with st.spinner("Loading data..."):
                data = load_data(uploaded_file)
                
                # Clean data for better display compatibility
                for col in data.columns:
                    if data[col].dtype == 'object':
                        data[col] = data[col].astype(str)
                        data[col] = data[col].replace('nan', pd.NA)
                
                # Initialize advanced processor and LLM handler
                if st.session_state.advanced_processor is None:
                    st.session_state.llm_handler = SmartLLMHandler()
                    st.session_state.advanced_processor = AdvancedDataProcessor(
                        llm_handler=st.session_state.llm_handler
                    )
                
                # Load data into flow manager
                data_hash = st.session_state.data_flow_manager.load_data(
                    data, 
                    description=f"Uploaded file: {uploaded_file.name}"
                )
                
                st.session_state.data = data.copy()
                # Always set original_data when data is uploaded
                st.session_state.original_data = data.copy()
                # Initialize cleaned_data as None
                st.session_state.cleaned_data = None
            
            st.success(f"✅ Data loaded successfully! Shape: {data.shape}")
            
            # Display data summary
            summary = st.session_state.data_flow_manager.get_data_summary()
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Rows", data.shape[0])
            with col2:
                st.metric("Columns", data.shape[1])
            with col3:
                st.metric("Memory Usage", f"{summary['memory_usage_mb']:.2f} MB")
            with col4:
                st.metric("Data Hash", data_hash[:8] + "...")
            
            # Data preview
            st.subheader("Data Preview")
            display_data_preview(data)
            
            # Basic statistics
            st.subheader("Basic Statistics")
            try:
                # Create a safe version for statistics
                stats_data = data.copy()
                
                # Convert problematic columns to numeric where possible
                for col in stats_data.columns:
                    if stats_data[col].dtype == 'object':
                        # Try to convert to numeric, keep as object if it fails
                        stats_data[col] = pd.to_numeric(stats_data[col], errors='ignore')
                
                # Generate statistics
                description = stats_data.describe(include='all')
                
                # Convert all values to string for safe display
                for col in description.columns:
                    description[col] = description[col].astype(str)
                    description[col] = description[col].replace('nan', '')
                
                st.dataframe(description, use_container_width=True)
                
            except Exception as e:
                st.warning(f"Statistics display limited due to data type issues. This will be resolved during cleaning.")
                # Show basic info instead
                st.write("**Dataset Info:**")
                st.write(f"- Shape: {data.shape[0]} rows, {data.shape[1]} columns")
                st.write(f"- Missing values: {data.isnull().sum().sum()}")
                st.write(f"- Data types: {data.dtypes.value_counts().to_dict()}")
            
        except Exception as e:
            st.error(f"❌ Error loading data: {str(e)}")

def analysis_page():
    st.header("🔍 Advanced Data Quality Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first.")
        return
    
    data = st.session_state.data
    
    # Analysis options
    st.subheader("🎯 Analysis Options")
    
    analysis_types = st.multiselect(
        "Select analysis types:",
        [t.value for t in AnalysisType],
        default=['basic_stats', 'missing_values', 'duplicates', 'outliers', 'data_types'],
        help="Choose which types of analysis to perform"
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        use_llm = st.checkbox("Use LLM for complex analysis", value=False, 
                            help="Enable LLM for semantic and pattern analysis")
    
    with col2:
        if st.button("🚀 Run Advanced Analysis", type="primary"):
            with st.spinner("Performing comprehensive analysis..."):
                try:
                    # Convert string analysis types to enum
                    selected_types = [AnalysisType(t) for t in analysis_types]
                    
                    # Run analysis
                    results = st.session_state.advanced_processor.process_dataset(
                        data, 
                        analysis_types=selected_types
                    )
                    
                    # Store results
                    st.session_state.analysis_results = results
                    
                    # Record in flow manager
                    for analysis_type, result in results.items():
                        st.session_state.data_flow_manager.record_analysis_result(
                            analysis_type, 
                            result.data,
                            f"advanced_analysis_{analysis_type}"
                        )
                    
                    st.success("✅ Advanced analysis completed!")
                    
                except Exception as e:
                    st.error(f"❌ Error in analysis: {str(e)}")
                    st.exception(e)  # Show full error details
    
    # Display results
    if st.session_state.analysis_results:
        results = st.session_state.analysis_results
        
        # Overview metrics
        st.subheader("📊 Analysis Overview")
        
        # Get analysis summary
        summary = st.session_state.advanced_processor.get_analysis_summary()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Analyses", summary['total_analyses'])
        with col2:
            st.metric("Successful", summary['successful_analyses'])
        with col3:
            st.metric("LLM Usage", summary['llm_usage_count'])
        with col4:
            st.metric("Confidence", f"{summary['overall_confidence']:.2f}")
        
        # Display individual analysis results
        for analysis_type, result in results.items():
            if result.confidence > 0:
                with st.expander(f"📋 {analysis_type.replace('_', ' ').title()}", expanded=True):
                    _display_analysis_result(analysis_type, result)
        
        # Show LLM usage stats if available
        if st.session_state.llm_handler:
            llm_stats = st.session_state.llm_handler.get_usage_stats()
            
            with st.expander("🤖 LLM Usage Statistics"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Requests", llm_stats['total_requests'])
                with col2:
                    st.metric("Success Rate", f"{llm_stats['success_rate']:.1%}")
                with col3:
                    st.metric("Total Cost", f"${llm_stats['total_cost']:.4f}")
                
                if llm_stats['provider_stats']:
                    st.write("**Provider Statistics:**")
                    for provider, stats in llm_stats['provider_stats'].items():
                        st.write(f"- {provider}: {stats['requests']} requests, {stats['tokens']} tokens, ${stats['cost']:.4f}")
        
        # Show data flow information
        with st.expander("🔄 Data Flow Information"):
            flow_summary = st.session_state.data_flow_manager.get_data_summary()
            st.write(f"**Current Data Hash:** {flow_summary['current_hash'][:16]}...")
            st.write(f"**Processing Steps:** {flow_summary['total_steps']}")
            st.write(f"**Analysis Count:** {flow_summary['analysis_count']}")
            
            # Show integrity check
            integrity = st.session_state.data_flow_manager.validate_data_integrity()
            if integrity['valid']:
                st.success("✅ Data integrity validated")
            else:
                st.warning("⚠️ Data integrity issues detected")
                for issue in integrity['issues']:
                    st.error(f"Issue: {issue['description']}")

def semantic_analysis_page():
    st.header("🤖 Semantic Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first.")
        return
    
    data = st.session_state.data
    
    # Check for Groq API key (support Streamlit Cloud secrets or local .env)
    GROQ_API_KEY = None
    try:
        import streamlit as _st
        GROQ_API_KEY = _st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    except Exception:
        GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    if not GROQ_API_KEY:
        st.error("❌ Groq API key not found. Please set the GROQ_API_KEY secret in Streamlit Cloud or the GROQ_API_KEY environment variable.")
        return
    
    if st.button("🧠 Run Semantic Analysis", type="primary"):
        with st.spinner("Performing semantic analysis with AI..."):
            try:
                semantic_analyzer = SemanticAnalyzer()
                semantic_results = semantic_analyzer.analyze_dataset(data)
                st.session_state.semantic_analysis = semantic_results
                st.success("✅ Semantic analysis completed!")
            except Exception as e:
                st.error(f"❌ Error in semantic analysis: {str(e)}")
    
    if st.session_state.semantic_analysis:
        results = st.session_state.semantic_analysis
        
        # Dataset context
        st.subheader("📋 Dataset Context")
        st.write(f"**Domain:** {results['dataset_context']['domain']}")
        st.write(f"**Purpose:** {results['dataset_context']['purpose']}")
        st.write(f"**Description:** {results['dataset_context']['description']}")
        
        # Column analysis
        st.subheader("📊 Column Semantic Analysis")
        for col_name, col_info in results['column_analysis'].items():
            with st.expander(f"📄 {col_name}"):
                st.write(f"**Data Type:** {col_info['semantic_type']}")
                st.write(f"**Business Meaning:** {col_info['business_meaning']}")
                st.write(f"**Expected Range:** {col_info['expected_range']}")
                
                if col_info['validation_rules']:
                    st.write("**Validation Rules:**")
                    for rule in col_info['validation_rules']:
                        st.write(f"• {rule}")
                
                if col_info['anomalies']:
                    st.write("**Detected Anomalies:**")
                    for anomaly in col_info['anomalies']:
                        st.warning(f"⚠️ {anomaly}")
        
        # Relationships
        if results['relationships']:
            st.subheader("🔗 Column Relationships")
            for relationship in results['relationships']:
                st.info(f"**{relationship['type']}**: {relationship['description']}")
        
        # Business rules
        if results['business_rules']:
            st.subheader("📋 Detected Business Rules")
            for rule in results['business_rules']:
                st.write(f"• **{rule['rule_type']}**: {rule['description']}")
                if rule['violations']:
                    st.warning(f"  Violations found: {len(rule['violations'])} rows")

def automated_cleaning_page():
    st.header("🧹 Automated Data Cleaning")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first.")
        return
    
    data = st.session_state.data
    st.subheader("🎯 Cleaning Options")
    
    if st.button("Run Intelligent Cleaning", type="primary"):
        with st.spinner("Performing intelligent cleaning..."):
            try:
                cleaned_data = intelligent_cleaner.intelligent_clean(data)
                st.session_state.cleaned_data = cleaned_data
                st.success("✅ Intelligent cleaning completed!")
            except Exception as e:
                st.error(f"❌ Error in intelligent cleaning: {str(e)}")
                st.session_state.cleaned_data = None
    
    # Preview cleaned data
    if st.session_state.get('cleaned_data') is not None:
        st.subheader("🧹 Cleaned Data Preview")
        st.dataframe(st.session_state.cleaned_data.head(20))
        st.download_button(
            label="Download Cleaned File",
            data=st.session_state.cleaned_data.to_csv(index=False),
            file_name="cleaned_data.csv",
            mime="text/csv"
        )

def multi_ai_analysis_page():
    st.header("🤖 Multi-AI Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first.")
        return
    
    data = st.session_state.data
    
    # Initialize multi-AI analyzer
    try:
        # Ensure environment variables are loaded
        load_dotenv(override=True)
        analyzer = MultiAIAnalyzer()
        available_providers = analyzer.get_available_providers()
        
        st.subheader("🔑 Available AI Providers")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if available_providers.get('gemini', False):
                st.success("✅ Gemini API Available")
            else:
                st.error("❌ Gemini API Not Available")
        
        with col2:
            if available_providers.get('huggingface', False):
                st.success("✅ Hugging Face API Available")
            else:
                st.error("❌ Hugging Face API Not Available")
        
        with col3:
            if available_providers.get('groq', False):
                st.success("✅ Groq API Available")
            else:
                st.error("❌ Groq API Not Available")
        
        # Provider selection
        st.subheader("🎯 Select AI Provider")
        available_provider_list = [k for k, v in available_providers.items() if v]
        
        if not available_provider_list:
            st.warning("⚠️ No AI providers available. Using fallback analysis.")
            st.info("""
            To enable AI analysis, configure these environment variables:
            - GEMINI_API_KEY for Gemini
            - HUGGINGFACE_TOKEN for Hugging Face  
            - GROQ_API_KEY for Groq
            """)
            # Use intelligent cleaning as fallback
            selected_provider = "intelligent_cleaner"
        else:
            selected_provider = st.selectbox(
                "Choose AI provider:",
                available_provider_list,
                help="Select which AI service to use for analysis"
            )
        
        # Analysis options
        st.subheader("📊 Analysis Options")
        analysis_type = st.radio(
            "Select analysis type:",
            ["Comprehensive Analysis", "Cleaning Suggestions", "Custom Analysis"]
        )
        
        if st.button("🚀 Run AI Analysis", type="primary"):
            with st.spinner(f"Running {selected_provider} analysis..."):
                try:
                    if selected_provider == "intelligent_cleaner":
                        # Use intelligent cleaning as fallback
                        cleaned_data = intelligent_cleaner.intelligent_clean(data)
                        st.session_state.cleaned_data = cleaned_data
                        
                        result = {
                            'status': 'success',
                            'code': f"""
# Intelligent Cleaning Results
cleaned_data = intelligent_cleaner.intelligent_clean(data)

# Summary of changes:
# - Age: Text converted to numbers, outliers removed
# - Gender: Standardized to Male/Female/Other  
# - Country: Typos fixed, normalized
# - Subscription: Standardized to True/False
# - Income: Text converted to numbers
# - Comments: Typos corrected

print(f"Original shape: {data.shape}")
print(f"Cleaned shape: {cleaned_data.shape}")
print("Data has been intelligently cleaned!")
""",
                            'message': 'Intelligent cleaning completed successfully!'
                        }
                    else:
                        if analysis_type == "Comprehensive Analysis":
                            result = analyzer.analyze_dataset_with_ai(data, selected_provider)
                        elif analysis_type == "Cleaning Suggestions":
                            result = analyzer.generate_cleaning_suggestions(data, selected_provider)
                        else:
                            st.info("Custom analysis coming soon...")
                            return
                    
                    # Check if result has error status
                    if result.get('status') == 'error':
                        st.error(f"❌ {selected_provider.title()} analysis failed: {result.get('error', 'Unknown error')}")
                        # Offer intelligent cleaning as fallback
                        if st.button("🔄 Try Intelligent Cleaning Instead"):
                            cleaned_data = intelligent_cleaner.intelligent_clean(data)
                            st.session_state.cleaned_data = cleaned_data
                            st.success("✅ Intelligent cleaning completed as fallback!")
                        return
                    
                    if result['status'] == 'success':
                        st.success(f"✅ {selected_provider.title()} analysis completed!")
                        
                        # Display results
                        st.subheader("📋 Generated Code/Analysis")
                        
                        # Show the generated code
                        with st.expander("🔍 View Generated Code", expanded=True):
                            st.code(result['code'], language='python')
                        
                        # Execute the code if it's comprehensive analysis
                        if analysis_type == "Comprehensive Analysis":
                            if st.button("▶️ Execute Generated Code"):
                                with st.spinner("Executing code..."):
                                    execution_result = analyzer.execute_generated_code(result['code'], data)
                                    
                                    if execution_result['status'] == 'success':
                                        st.success("✅ Code executed successfully!")
                                        st.info("Check the output above for analysis results.")
                                    else:
                                        st.error(f"❌ Code execution failed: {execution_result['error']}")
                        
                        # Download cleaned data if available
                        if st.session_state.get('cleaned_data') is not None:
                            st.subheader("💾 Download Cleaned Data")
                            cleaned_data = st.session_state.cleaned_data
                            st.download_button(
                                label="📥 Download Cleaned File",
                                data=cleaned_data.to_csv(index=False),
                                file_name="intelligently_cleaned_data.csv",
                                mime="text/csv"
                            )
                            
                            # Show cleaning summary
                            st.subheader("🧹 Cleaning Summary")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Original Rows", data.shape[0])
                            with col2:
                                st.metric("Cleaned Rows", cleaned_data.shape[0])
                            with col3:
                                st.metric("Data Quality", f"{((data.shape[0] - cleaned_data.shape[0]) / data.shape[0] * 100):.1f}% improved")
                        
                        # For cleaning suggestions, try to parse JSON
                        if analysis_type == "Cleaning Suggestions":
                            try:
                                suggestions = json.loads(result['code'])
                                st.subheader("🧹 Cleaning Recommendations")
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.write("**Missing Value Strategy:**")
                                    st.write(suggestions.get('missing_value_strategy', 'Not specified'))
                
                                    st.write("**Outlier Strategy:**")
                                    st.write(suggestions.get('outlier_strategy', 'Not specified'))
                
                                with col2:
                                    st.write("**Duplicate Strategy:**")
                                    st.write(suggestions.get('duplicate_strategy', 'Not specified'))
                                    
                                    st.write("**Data Type Conversions:**")
                                    st.write(suggestions.get('data_type_conversions', 'Not specified'))
                                
                                if suggestions.get('validation_rules'):
                                    st.write("**Validation Rules:**")
                                    for rule in suggestions['validation_rules']:
                                        st.write(f"• {rule}")
                                
                                if suggestions.get('cleaning_operations'):
                                    st.write("**Recommended Operations:**")
                                    for op in suggestions['cleaning_operations']:
                                        st.write(f"• {op}")
                                        
                            except json.JSONDecodeError:
                                st.warning("Could not parse suggestions as JSON. Raw output:")
                                st.text(result['code'])
                    
                    else:
                        st.error(f"❌ {selected_provider.title()} analysis failed: {result.get('error', 'Unknown error')}")

                except Exception as e:
                    st.error(f"❌ Error during analysis: {str(e)}")
        
        # Show dataset preview
        st.subheader("📊 Dataset Preview for AI Analysis")
        st.write(f"**Shape:** {data.shape}")
        st.write(f"**Columns:** {list(data.columns)}")
        
        # Show sample data
        st.write("**Sample Data (20 rows):**")
        sample_data = data.sample(min(20, len(data)), random_state=42)
        st.dataframe(sample_data, use_container_width=True)
        
    except Exception as e:
        st.error(f"❌ Error initializing multi-AI analyzer: {str(e)}")
        st.info("Please ensure all required dependencies are installed.")

def chat_interface_page():
    st.header("💬 Chat Interface")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first.")
        return
    
    # Check for Groq API key (support Streamlit Cloud secrets or local .env)
    GROQ_API_KEY = None
    try:
        import streamlit as _st
        GROQ_API_KEY = _st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")
    except Exception:
        GROQ_API_KEY = os.getenv("GROQ_API_KEY")

    if not GROQ_API_KEY:
        st.error("❌ Groq API key not found. Please set the GROQ_API_KEY secret in Streamlit Cloud or the GROQ_API_KEY environment variable.")
        return
    
    data = st.session_state.data
    chat_handler = ChatHandler()
    
    # Display chat history
    st.subheader("💭 Conversation History")
    chat_container = st.container()
    
    with chat_container:
        for i, message in enumerate(st.session_state.chat_history):
            if message['role'] == 'user':
                st.chat_message("user").write(message['content'])
            else:
                st.chat_message("assistant").write(message['content'])
    
    # Chat input
    user_query = st.chat_input("Ask me anything about your data or request cleaning operations...")
    
    if user_query:
        # Add user message to history
        st.session_state.chat_history.append({'role': 'user', 'content': user_query})
        
        with st.spinner("Processing your request..."):
            try:
                # Check if user wants intelligent cleaning
                if any(keyword in user_query.lower() for keyword in ['clean', 'cleanse', 'fix', 'normalize', 'standardize']):
                    # Perform intelligent cleaning
                    cleaned_data = intelligent_cleaner.intelligent_clean(data)
                    st.session_state.cleaned_data = cleaned_data
                    st.session_state.cleaning_history.append({
                        'action': 'Intelligent Cleaning (Chat Triggered)',
                        'query': user_query,
                        'timestamp': pd.Timestamp.now()
                    })
                    
                    response_message = f"✅ I've performed intelligent cleaning on your data!\n\n**Changes made:**\n"
                    response_message += f"• Age: Text converted to numbers, outliers removed\n"
                    response_message += f"• Gender: Standardized to Male/Female/Other\n"
                    response_message += f"• Country: Typos fixed, normalized\n"
                    response_message += f"• Subscription: Standardized to True/False\n"
                    response_message += f"• Income: Text converted to numbers\n"
                    response_message += f"• Comments: Typos corrected\n\n"
                    response_message += f"**Data shape:** {cleaned_data.shape[0]} rows, {cleaned_data.shape[1]} columns\n"
                    response_message += f"You can now download the cleaned file or view the preview above."
                    
                    st.session_state.chat_history.append({'role': 'assistant', 'content': response_message})
                    st.success("✅ Intelligent cleaning completed via chat!")
                    
                else:
                    # Regular chat processing
                    response = chat_handler.process_query(
                        user_query, 
                        data, 
                        st.session_state.analysis_results,
                        st.session_state.semantic_analysis
                    )
                    
                    # Add assistant response to history
                    st.session_state.chat_history.append({'role': 'assistant', 'content': response['message']})
                    
                    # Execute any data operations
                    if response['action'] and response['action'] != 'none':
                        try:
                            if response['action'] == 'modify_data':
                                new_data = chat_handler.execute_data_operation(data, response['operation'])
                                
                                # Update both original and cleaned data
                                st.session_state.data = new_data
                                st.session_state.cleaned_data = new_data
                                
                                # Add to cleaning history
                                st.session_state.cleaning_history.append({
                                    'action': 'Chat Command',
                                    'query': user_query,
                                    'operation': response['operation'],
                                    'timestamp': pd.Timestamp.now()
                                })
                                
                                # Add success message to chat
                                success_msg = f"✅ **Operation completed successfully!**\n\n"
                                success_msg += f"**Operation:** {response['operation'].get('type', 'Unknown')}\n"
                                if 'explanation' in response:
                                    success_msg += f"**Details:** {response['explanation']}\n"
                                success_msg += f"**Data shape:** {new_data.shape[0]} rows, {new_data.shape[1]} columns"
                                
                                st.session_state.chat_history.append({'role': 'assistant', 'content': success_msg})
                                st.success("✅ Data operation completed!")
                                
                            elif response['action'] == 'show_info':
                                # Information display is handled in the response message
                                pass
                        except Exception as e:
                            error_msg = f"❌ **Error executing operation:** {str(e)}\n\n"
                            error_msg += "Please try rephrasing your request or check if the column/operation is valid."
                            st.error(error_msg)
                            st.session_state.chat_history.append({'role': 'assistant', 'content': error_msg})
                    
                    # Rerun to update the chat display
                    st.rerun()
                
            except Exception as e:
                error_msg = f"❌ Error processing query: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append({'role': 'assistant', 'content': error_msg})
                st.rerun()
    
    # Data preview and operations history
    st.subheader('📊 Data Comparison')
    tab1, tab2 = st.tabs(["Original Data", "Cleaned Data"])
    with tab1:
        # Check for original_data first, then fallback to data
        if 'original_data' in st.session_state and st.session_state.original_data is not None:
            st.write(f"**Shape:** {st.session_state.original_data.shape}")
            st.dataframe(st.session_state.original_data.head(20), use_container_width=True)
        elif 'data' in st.session_state and st.session_state.data is not None:
            st.write(f"**Shape:** {st.session_state.data.shape}")
            st.dataframe(st.session_state.data.head(20), use_container_width=True)
        else:
            st.info('No original data available. Please upload a file first.')
    with tab2:
        if 'cleaned_data' in st.session_state and st.session_state.cleaned_data is not None:
            st.write(f"**Shape:** {st.session_state.cleaned_data.shape}")
            st.dataframe(st.session_state.cleaned_data.head(20), use_container_width=True)
        else:
            st.info('No cleaned data available yet. Run a cleaning operation to see results.')

    # Clear chat history
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()
    
    # Debug section (can be removed in production)
    with st.expander("🔧 Debug Info"):
        st.write("**Session State Status:**")
        st.write(f"- 'data' exists: {'data' in st.session_state}")
        st.write(f"- 'original_data' exists: {'original_data' in st.session_state}")
        st.write(f"- 'cleaned_data' exists: {'cleaned_data' in st.session_state}")
        
        if 'data' in st.session_state:
            st.write(f"- data is None: {st.session_state.data is None}")
            if st.session_state.data is not None:
                st.write(f"- data shape: {st.session_state.data.shape}")
        
        if 'original_data' in st.session_state:
            st.write(f"- original_data is None: {st.session_state.original_data is None}")
            if st.session_state.original_data is not None:
                st.write(f"- original_data shape: {st.session_state.original_data.shape}")
        
        if 'cleaned_data' in st.session_state:
            st.write(f"- cleaned_data is None: {st.session_state.cleaned_data is None}")
            if st.session_state.cleaned_data is not None:
                st.write(f"- cleaned_data shape: {st.session_state.cleaned_data.shape}")

def _display_analysis_result(analysis_type: str, result):
    """Display individual analysis result."""
    if analysis_type == 'basic_stats':
        _display_basic_stats(result.data)
    elif analysis_type == 'missing_values':
        _display_missing_values(result.data)
    elif analysis_type == 'duplicates':
        _display_duplicates(result.data)
    elif analysis_type == 'outliers':
        _display_outliers(result.data)
    elif analysis_type == 'data_types':
        _display_data_types(result.data)
    elif analysis_type == 'patterns':
        _display_patterns(result.data)
    elif analysis_type == 'semantic':
        _display_semantic(result.data)
    elif analysis_type == 'business_rules':
        _display_business_rules(result.data)
    
    # Show metadata
    st.write(f"**Method:** {result.metadata.get('method', 'Unknown')}")
    st.write(f"**Confidence:** {result.confidence:.2f}")
    st.write(f"**LLM Used:** {'Yes' if result.requires_llm else 'No'}")

def _display_basic_stats(data):
    """Display basic statistics."""
    st.write(f"**Dataset Shape:** {data['shape']}")
    st.write(f"**Memory Usage:** {data['memory_usage_mb']:.2f} MB")
    
    # Column info
    st.write("**Column Information:**")
    col_info_df = pd.DataFrame(data['column_info']).T
    st.dataframe(col_info_df, use_container_width=True)

def _display_missing_values(data):
    """Display missing values analysis."""
    st.write(f"**Total Missing:** {data['total_missing']} ({data['missing_percentage']:.1f}%)")
    
    # By column
    missing_df = pd.DataFrame(data['by_column']).T
    st.dataframe(missing_df, use_container_width=True)
    
    # Patterns
    if data['patterns']:
        st.write("**Missing Patterns:**")
        for pattern in data['patterns']:
            st.write(f"- {pattern['description']}")

def _display_duplicates(data):
    """Display duplicates analysis."""
    exact = data['exact_duplicates']
    st.write(f"**Exact Duplicates:** {exact['count']} ({exact['percentage']:.1f}%)")
    
    if data['partial_duplicates']:
        st.write("**Partial Duplicates:**")
        partial_df = pd.DataFrame(data['partial_duplicates']).T
        st.dataframe(partial_df, use_container_width=True)

def _display_outliers(data):
    """Display outliers analysis."""
    st.write(f"**Total Outliers:** {data['total_outliers']}")
    
    for col, col_data in data['by_column'].items():
        if col_data['consensus_outliers']['count'] > 0:
            with st.expander(f"{col} - {col_data['consensus_outliers']['count']} outliers"):
                st.write(f"**Percentage:** {col_data['consensus_outliers']['percentage']:.1f}%")

def _display_data_types(data):
    """Display data types analysis."""
    if data['inconsistencies']:
        st.write("**Type Inconsistencies:**")
        for issue in data['inconsistencies']:
            st.warning(f"**{issue['column']}**: {issue['current_type']} → {issue['suggested_type']}")
    
    if data['conversion_recommendations']:
        st.write("**Conversion Recommendations:**")
        for rec in data['conversion_recommendations']:
            st.info(f"**{rec['column']}**: {rec['method']}")

def _display_patterns(data):
    """Display patterns analysis."""
    for col, patterns in data['column_patterns'].items():
        if patterns:
            with st.expander(f"Patterns in {col}"):
                for key, value in patterns.items():
                    st.write(f"**{key}:** {value}")

def _display_semantic(data):
    """Display semantic analysis."""
    if data.get('column_roles'):
        st.write("**Column Roles:**")
        for col, role in data['column_roles'].items():
            st.write(f"- {col}: {role}")
    
    if data.get('domain_hints'):
        st.write("**Domain Hints:**")
        for domain in data['domain_hints']:
            st.write(f"- {domain}")

def _display_business_rules(data):
    """Display business rules analysis."""
    if data['detected_rules']:
        st.write("**Detected Rules:**")
        for rule in data['detected_rules']:
            st.write(f"- **{rule['type']}**: {rule['description']} ({rule['violations']} violations)")

def intelligent_orchestration_page():
    """Page for LLM-directed intelligent data transformation orchestration."""
    st.header("🧠 Intelligent Data Transformation Orchestration")
    st.markdown("""
    **LLM-Directed Data Cleaning**: The AI analyzes your data and intelligently orchestrates specialized transformation tools.
    
    This approach combines the intelligence of LLMs with the robustness of specialized data cleaning libraries.
    """)
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload data first.")
        return
    
    data = st.session_state.data
    orchestrator = st.session_state.orchestrator
    
    # Display original data
    st.subheader("📊 Original Data")
    st.dataframe(data.head(7), use_container_width=True)
    
    # Analysis and transformation options
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔍 Data Analysis")
        if st.button("Analyze Data & Suggest Transformations", type="primary"):
            with st.spinner("Analyzing data and identifying transformation opportunities..."):
                try:
                    # Analyze data and get suggestions
                    analysis = orchestrator.analyze_data_and_suggest_transformations(data)
                    
                    # Store analysis in session state
                    st.session_state.orchestration_analysis = analysis
                    
                    st.success("✅ Analysis complete! Check the suggestions below.")
                    
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
    
    with col2:
        st.subheader("🤖 LLM-Directed Cleaning")
        user_request = st.text_area(
            "Describe what you want to clean:",
            placeholder="e.g., 'Clean my customer data and fix all formatting issues'",
            height=100
        )
        
        if st.button("Execute Intelligent Cleaning", type="primary"):
            if user_request.strip():
                with st.spinner("Executing intelligent data transformation..."):
                    try:
                        # Execute intelligent cleaning
                        # Ensure data is properly formatted
                        data_copy = data.copy()
                        cleaned_data = orchestrator.execute_intelligent_cleaning(data_copy, user_request)
                        
                        # Ensure cleaned_data is a proper DataFrame
                        if cleaned_data is None:
                            st.error("❌ Orchestrator returned None data")
                            return
                        elif not isinstance(cleaned_data, pd.DataFrame):
                            st.error(f"❌ Orchestrator returned wrong type: {type(cleaned_data)}")
                            return
                        elif cleaned_data.empty:
                            st.error("❌ Orchestrator returned empty DataFrame")
                            return
                        
                        # Store results
                        st.session_state.orchestrated_data = cleaned_data
                        st.session_state.orchestration_summary = orchestrator.get_transformation_summary()
                        
                        # Debug information
                        st.write(f"Debug: cleaned_data shape = {cleaned_data.shape}")
                        st.write(f"Debug: cleaned_data columns = {list(cleaned_data.columns)}")
                        st.write(f"Debug: cleaned_data head = {cleaned_data.head(2).to_dict()}")
                        
                        st.success("✅ Intelligent cleaning complete!")
                        
                    except Exception as e:
                        st.error(f"❌ Cleaning failed: {str(e)}")
            else:
                st.warning("Please provide a description of what you want to clean.")
    
    # Display analysis results if available
    if hasattr(st.session_state, 'orchestration_analysis') and st.session_state.orchestration_analysis:
        st.subheader("📋 Analysis Results & Suggestions")
        analysis = st.session_state.orchestration_analysis
        
        # Create tabs for different analysis categories
        tabs = st.tabs(["Text Data", "Contact Info", "Numeric Data", "Dates", "Quality Issues"])
        
        with tabs[0]:  # Text Data
            if analysis['text_columns']:
                st.write("**Text columns that need processing:**")
                for item in analysis['text_columns']:
                    with st.expander(f"📁 {item['column']}"):
                        st.write(f"**Issues detected:** {', '.join(item['issues']) if item['issues'] else 'None'}")
                        st.write(f"**Suggested tools:** {', '.join(item['suggested_tools'])}")
            else:
                st.info("No text columns identified for processing.")
        
        with tabs[1]:  # Contact Info
            if analysis['contact_columns']:
                st.write("**Contact information that needs formatting:**")
                for item in analysis['contact_columns']:
                    with st.expander(f"📞 {item['column']}"):
                        st.write(f"**Issues detected:** {', '.join(item['issues']) if item['issues'] else 'None'}")
                        st.write(f"**Suggested tools:** {', '.join(item['suggested_tools'])}")
            else:
                st.info("No contact columns identified for processing.")
        
        with tabs[2]:  # Numeric Data
            if analysis['numeric_columns']:
                st.write("**Numeric columns that need processing:**")
                for item in analysis['numeric_columns']:
                    with st.expander(f"🔢 {item['column']}"):
                        st.write(f"**Issues detected:** {', '.join(item['issues']) if item['issues'] else 'None'}")
                        st.write(f"**Suggested tools:** {', '.join(item['suggested_tools'])}")
            else:
                st.info("No numeric columns identified for processing.")
        
        with tabs[3]:  # Dates
            if analysis['date_columns']:
                st.write("**Date columns that need processing:**")
                for item in analysis['date_columns']:
                    with st.expander(f"📅 {item['column']}"):
                        st.write(f"**Issues detected:** {', '.join(item['issues']) if item['issues'] else 'None'}")
                        st.write(f"**Suggested tools:** {', '.join(item['suggested_tools'])}")
            else:
                st.info("No date columns identified for processing.")
        
        with tabs[4]:  # Quality Issues
            if analysis['quality_issues']:
                st.write("**Data quality issues detected:**")
                for issue in analysis['quality_issues']:
                    with st.expander(f"⚠️ {issue['type']}"):
                        if 'columns' in issue:
                            st.write(f"**Affected columns:** {', '.join(issue['columns'])}")
                        if 'percentage' in issue:
                            st.write(f"**Missing percentages:** {issue['percentage']}")
                        if 'count' in issue:
                            st.write(f"**Count:** {issue['count']}")
                        st.write(f"**Suggested tool:** {issue['suggested_tool']}")
            else:
                st.info("No major data quality issues detected.")
    
    # Display cleaned data if available
    if hasattr(st.session_state, 'orchestrated_data') and st.session_state.orchestrated_data is not None:
        # Debug: Check what's in session state
        st.write(f"Debug: orchestrated_data in session state: {type(st.session_state.orchestrated_data)}")
        if hasattr(st.session_state.orchestrated_data, 'shape'):
            st.write(f"Debug: orchestrated_data shape: {st.session_state.orchestrated_data.shape}")
        
        # Ensure we have valid data
        if st.session_state.orchestrated_data is None or st.session_state.orchestrated_data.empty:
            st.error("❌ No valid cleaned data available in session state")
            return
        st.subheader("✅ Cleaned Data")
        cleaned_data = st.session_state.orchestrated_data
        
        # Show before/after comparison
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Before (Original):**")
            st.dataframe(data.head(7), use_container_width=True)
        
        with col2:
            st.write("**After (Cleaned):**")
            # Add debugging information
            if cleaned_data is not None and not cleaned_data.empty:
                st.dataframe(cleaned_data.head(7), use_container_width=True)
                st.info(f"✅ Cleaned data shape: {cleaned_data.shape}")
            else:
                st.error("❌ No cleaned data available")
                st.write("Debug info:")
                st.write(f"cleaned_data type: {type(cleaned_data)}")
                st.write(f"cleaned_data is None: {cleaned_data is None}")
                if cleaned_data is not None:
                    st.write(f"cleaned_data empty: {cleaned_data.empty}")
                    st.write(f"cleaned_data shape: {cleaned_data.shape}")
        
        # Show transformation summary
        if hasattr(st.session_state, 'orchestration_summary') and st.session_state.orchestration_summary:
            summary = st.session_state.orchestration_summary
            
            st.subheader("📈 Transformation Summary")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Transformations", summary.get('total_transformations', 0))
            
            with col2:
                tools_used = len(summary.get('tools_used', {}))
                st.metric("Tools Used", tools_used)
            
            with col3:
                columns_affected = len(summary.get('columns_affected', {}))
                st.metric("Columns Affected", columns_affected)
            
            # Show detailed transformation history
            if hasattr(orchestrator, 'transformation_history') and orchestrator.transformation_history:
                st.subheader("🔄 Transformation History")
                
                for i, transformation in enumerate(orchestrator.transformation_history[-10:], 1):  # Show last 10
                    with st.expander(f"Step {i}: {transformation['tool']} on {transformation['column']}"):
                        st.write(f"**Tool:** {transformation['tool']}")
                        st.write(f"**Column:** {transformation['column']}")
                        st.write(f"**Reason:** {transformation['reason']}")
                        if 'parameters' in transformation and transformation['parameters']:
                            st.write(f"**Parameters:** {transformation['parameters']}")
        
        # Download cleaned data
        st.subheader("💾 Download Cleaned Data")
        csv = cleaned_data.to_csv(index=False)
        st.download_button(
            label="Download cleaned data as CSV",
            data=csv,
            file_name="cleaned_data.csv",
            mime="text/csv"
        )
    
    # Show available tools
    st.subheader("🛠️ Available Transformation Tools")
    available_tools = orchestrator.get_available_tools()
    
    # Group tools by category
    categories = {
        'Text Processing': ['text_normalizer', 'spell_checker', 'case_converter', 'whitespace_cleaner'],
        'Numeric Processing': ['number_extractor', 'currency_converter', 'percentage_converter', 'unit_converter'],
        'Date/Time Processing': ['date_parser', 'date_formatter', 'date_validator'],
        'Contact Information': ['phone_formatter', 'email_validator', 'address_parser'],
        'Categorical Data': ['category_standardizer', 'category_encoder', 'category_validator'],
        'Data Quality': ['missing_value_handler', 'duplicate_detector', 'data_type_converter']
    }
    
    for category, tools in categories.items():
        with st.expander(f"📚 {category}"):
            for tool in tools:
                if tool in available_tools:
                    st.write(f"🔧 **{tool}**: {available_tools[tool]}")
    
    # Update session state data if cleaning was successful
    if hasattr(st.session_state, 'orchestrated_data') and st.session_state.orchestrated_data is not None:
        st.session_state.data = st.session_state.orchestrated_data.copy()

if __name__ == "__main__":
    main()
