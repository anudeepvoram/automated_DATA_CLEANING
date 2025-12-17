import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import io

def load_data(uploaded_file):
    """Load data from uploaded file with error handling."""
    try:
        # Get file extension
        file_extension = uploaded_file.name.split('.')[-1].lower()
        
        if file_extension == 'csv':
            # Try different encodings for CSV
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    uploaded_file.seek(0)
                    data = pd.read_csv(uploaded_file, encoding=encoding)
                    return data
                except UnicodeDecodeError:
                    continue
            
            # If all encodings fail, try with error handling
            uploaded_file.seek(0)
            data = pd.read_csv(uploaded_file)
            return data
        
        elif file_extension in ['xlsx', 'xls']:
            data = pd.read_excel(uploaded_file)
            return data
        
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
    
    except Exception as e:
        raise ValueError(f"Error loading file: {str(e)}")

def display_data_preview(data, max_rows=10):
    """Display a preview of the data with enhanced formatting."""
    # Create a safe copy for preview that handles mixed types
    preview_data = data.head(max_rows).copy()
    
    # Convert all columns to string to avoid Arrow serialization issues
    for col in preview_data.columns:
        preview_data[col] = preview_data[col].astype(str)
        # Replace 'nan' strings with empty for better display
        preview_data[col] = preview_data[col].replace('nan', '')
    
    st.dataframe(
        preview_data,
        use_container_width=True,
        height=min(400, (len(preview_data) + 1) * 35)
    )
    
    # Show data info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.write(f"**Shape:** {data.shape}")
    with col2:
        st.write(f"**Data Types:** {data.dtypes.nunique()} unique")
    with col3:
        missing_pct = (data.isnull().sum().sum() / data.size) * 100
        st.write(f"**Missing:** {missing_pct:.1f}%")

def create_missing_values_chart(data):
    """Create a visualization for missing values."""
    missing_data = data.isnull().sum()
    missing_percentage = (missing_data / len(data)) * 100
    
    if missing_data.sum() == 0:
        st.info("🎉 No missing values found in the dataset!")
        return
    
    # Create bar chart
    fig = px.bar(
        x=missing_data.index,
        y=missing_percentage.values,
        title="Missing Values by Column",
        labels={'x': 'Columns', 'y': 'Missing Percentage (%)'},
        color=missing_percentage.values,
        color_continuous_scale='Reds'
    )
    
    fig.update_layout(
        xaxis_tickangle=-45,
        height=400,
        showlegend=False
    )
    
    st.plotly_chart(fig, use_container_width=True)

def create_data_quality_dashboard(data, analysis_results):
    """Create a comprehensive data quality dashboard."""
    if not analysis_results:
        st.warning("No analysis results available. Please run data analysis first.")
        return
    
    # Overview metrics
    st.subheader("📊 Data Quality Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        missing_pct = analysis_results.get('missing_values', {}).get('missing_percentage', 0)
        st.metric(
            "Missing Data",
            f"{missing_pct:.1f}%",
            delta=None,
            delta_color="inverse"
        )
    
    with col2:
        duplicate_count = analysis_results.get('duplicates', {}).get('count', 0)
        st.metric("Duplicates", duplicate_count)
    
    with col3:
        outlier_count = analysis_results.get('outliers', {}).get('total_outliers', 0)
        st.metric("Outliers", outlier_count)
    
    with col4:
        type_issues = len(analysis_results.get('data_types', {}).get('inconsistencies', []))
        st.metric("Type Issues", type_issues)
    
    # Detailed visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🕳️ Missing Values Distribution")
        create_missing_values_chart(data)
    
    with col2:
        st.subheader("📈 Data Types Distribution")
        create_data_types_chart(data)

def create_data_types_chart(data):
    """Create a chart showing distribution of data types."""
    type_counts = data.dtypes.value_counts()
    
    fig = px.pie(
        values=type_counts.values,
        names=type_counts.index,
        title="Data Types Distribution"
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=300)
    
    st.plotly_chart(fig, use_container_width=True)

def create_correlation_heatmap(data):
    """Create a correlation heatmap for numeric columns."""
    numeric_data = data.select_dtypes(include=[np.number])
    
    if len(numeric_data.columns) < 2:
        st.info("Need at least 2 numeric columns for correlation analysis.")
        return
    
    correlation_matrix = numeric_data.corr()
    
    fig = px.imshow(
        correlation_matrix,
        text_auto=True,
        aspect="auto",
        title="Correlation Matrix",
        color_continuous_scale='RdBu_r'
    )
    
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

def create_outlier_visualization(data, column):
    """Create box plot and histogram for outlier visualization."""
    if column not in data.columns:
        st.error(f"Column '{column}' not found.")
        return
    
    if not pd.api.types.is_numeric_dtype(data[column]):
        st.error(f"Column '{column}' is not numeric.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Box plot
        fig_box = px.box(
            y=data[column],
            title=f"Box Plot - {column}",
            points="outliers"
        )
        st.plotly_chart(fig_box, use_container_width=True)
    
    with col2:
        # Histogram
        fig_hist = px.histogram(
            data,
            x=column,
            title=f"Distribution - {column}",
            nbins=30
        )
        st.plotly_chart(fig_hist, use_container_width=True)

def export_cleaning_report(cleaning_history, data_summary):
    """Generate a comprehensive cleaning report."""
    report = []
    report.append("# Data Cleaning Report")
    report.append("=" * 50)
    report.append("")
    
    # Data summary
    report.append("## Dataset Summary")
    report.append(f"- Final shape: {data_summary['shape']}")
    report.append(f"- Total missing values: {data_summary['missing_values']}")
    report.append(f"- Data types: {data_summary['data_types']}")
    report.append("")
    
    # Cleaning operations
    report.append("## Cleaning Operations Performed")
    for i, operation in enumerate(cleaning_history, 1):
        report.append(f"{i}. **{operation['action']}**")
        if 'report' in operation and 'changes' in operation['report']:
            for change in operation['report']['changes']:
                report.append(f"   - {change}")
        report.append("")
    
    return "\n".join(report)

def validate_data_quality(data):
    """Perform quick data quality validation."""
    issues = []
    
    # Check for completely empty columns
    empty_cols = data.columns[data.isnull().all()].tolist()
    if empty_cols:
        issues.append(f"Completely empty columns: {empty_cols}")
    
    # Check for columns with single value
    single_value_cols = []
    for col in data.columns:
        if data[col].nunique() == 1:
            single_value_cols.append(col)
    
    if single_value_cols:
        issues.append(f"Columns with single value: {single_value_cols}")
    
    # Check for high missing percentage
    high_missing = []
    for col in data.columns:
        missing_pct = (data[col].isnull().sum() / len(data)) * 100
        if missing_pct > 80:
            high_missing.append(f"{col} ({missing_pct:.1f}%)")
    
    if high_missing:
        issues.append(f"Columns with >80% missing: {high_missing}")
    
    # Check for potential ID columns
    potential_ids = []
    for col in data.columns:
        if data[col].nunique() == len(data) and len(data) > 1:
            potential_ids.append(col)
    
    if potential_ids:
        issues.append(f"Potential ID columns (all unique): {potential_ids}")
    
    return issues

def format_data_summary(data):
    """Create a formatted summary of the dataset."""
    summary = {
        'shape': data.shape,
        'columns': list(data.columns),
        'data_types': data.dtypes.value_counts().to_dict(),
        'missing_values': data.isnull().sum().sum(),
        'missing_percentage': round((data.isnull().sum().sum() / data.size) * 100, 2),
        'duplicate_rows': data.duplicated().sum(),
        'memory_usage': f"{data.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    }
    
    return summary

def create_data_profiling_report(data):
    """Create a comprehensive data profiling report."""
    st.subheader("📋 Data Profiling Report")
    
    # Basic information
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Dataset Overview**")
        st.write(f"- Rows: {data.shape[0]:,}")
        st.write(f"- Columns: {data.shape[1]:,}")
        st.write(f"- Memory Usage: {data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
    with col2:
        st.write("**Data Quality Metrics**")
        missing_cells = data.isnull().sum().sum()
        total_cells = data.size
        st.write(f"- Missing Cells: {missing_cells:,} ({(missing_cells/total_cells)*100:.1f}%)")
        st.write(f"- Duplicate Rows: {data.duplicated().sum():,}")
        st.write(f"- Complete Rows: {data.dropna().shape[0]:,}")
    
    # Column-wise analysis
    st.write("**Column Analysis**")
    
    column_info = []
    for col in data.columns:
        col_data = data[col]
        info = {
            'Column': col,
            'Type': str(col_data.dtype),
            'Non-Null': f"{col_data.count():,}",
            'Missing': f"{col_data.isnull().sum():,}",
            'Missing %': f"{(col_data.isnull().sum() / len(data)) * 100:.1f}%",
            'Unique': f"{col_data.nunique():,}"
        }
        
        if pd.api.types.is_numeric_dtype(col_data):
            info['Min'] = f"{col_data.min():.2f}" if pd.notna(col_data.min()) else "N/A"
            info['Max'] = f"{col_data.max():.2f}" if pd.notna(col_data.max()) else "N/A"
        else:
            top_value = col_data.mode().iloc[0] if len(col_data.mode()) > 0 else "N/A"
            info['Top Value'] = str(top_value)[:20] + "..." if len(str(top_value)) > 20 else str(top_value)
        
        column_info.append(info)
    
    profile_df = pd.DataFrame(column_info)
    st.dataframe(profile_df, use_container_width=True)

def create_before_after_comparison(original_data, cleaned_data):
    """Create a before/after comparison of the cleaning process."""
    st.subheader("🔄 Before vs After Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Before Cleaning**")
        st.metric("Rows", original_data.shape[0])
        st.metric("Columns", original_data.shape[1])
        st.metric("Missing Values", original_data.isnull().sum().sum())
        st.metric("Duplicates", original_data.duplicated().sum())
    
    with col2:
        st.write("**After Cleaning**")
        st.metric(
            "Rows", 
            cleaned_data.shape[0],
            delta=cleaned_data.shape[0] - original_data.shape[0]
        )
        st.metric(
            "Columns", 
            cleaned_data.shape[1],
            delta=cleaned_data.shape[1] - original_data.shape[1]
        )
        st.metric(
            "Missing Values", 
            cleaned_data.isnull().sum().sum(),
            delta=cleaned_data.isnull().sum().sum() - original_data.isnull().sum().sum()
        )
        st.metric(
            "Duplicates", 
            cleaned_data.duplicated().sum(),
            delta=cleaned_data.duplicated().sum() - original_data.duplicated().sum()
        )

def safe_column_name(name):
    """Convert column name to a safe identifier for calculations."""
    import re
    # Replace special characters with underscores
    safe_name = re.sub(r'[^a-zA-Z0-9_]', '_', str(name))
    # Ensure it doesn't start with a number
    if safe_name[0].isdigit():
        safe_name = f"col_{safe_name}"
    return safe_name

def detect_column_patterns(data):
    """Detect common patterns in column names and data."""
    patterns = {}
    
    # Detect potential calculated fields
    for col in data.columns:
        col_lower = col.lower()
        if any(word in col_lower for word in ['total', 'sum', 'amount']):
            patterns[col] = 'potential_calculated_field'
        elif any(word in col_lower for word in ['id', 'key', 'identifier']):
            patterns[col] = 'identifier'
        elif any(word in col_lower for word in ['date', 'time', 'created', 'updated']):
            patterns[col] = 'temporal'
        elif any(word in col_lower for word in ['name', 'title', 'description']):
            patterns[col] = 'text_field'
        elif any(word in col_lower for word in ['price', 'cost', 'salary', 'revenue']):
            patterns[col] = 'monetary'
        elif any(word in col_lower for word in ['age', 'year', 'count', 'quantity']):
            patterns[col] = 'numeric_measure'
    
    return patterns
