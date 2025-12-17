import sympy as sp
import numpy as np
import pandas as pd
from sympy import symbols, sympify, simplify
import re

class Calculator:
    """Mathematical calculator tool for precise calculations and formula evaluation."""
    
    def __init__(self):
        self.variables = {}
        self.functions = {
            'sqrt': sp.sqrt,
            'sin': sp.sin,
            'cos': sp.cos,
            'tan': sp.tan,
            'log': sp.log,
            'ln': sp.log,
            'exp': sp.exp,
            'abs': sp.Abs,
            'round': lambda x, n=0: sp.Float(round(float(x), int(n)))
        }
    
    def evaluate_expression(self, expression, variables=None):
        """Evaluate a mathematical expression with optional variables."""
        try:
            # Prepare variables
            if variables:
                self.variables.update(variables)
            
            # Replace function names with sympy equivalents
            processed_expr = self._preprocess_expression(expression)
            
            # Create symbolic expression
            expr = sympify(processed_expr, locals=self.functions)
            
            # Substitute variables if provided
            if self.variables:
                expr = expr.subs(self.variables)
            
            # Evaluate the expression
            result = expr.evalf()
            
            return float(result) if result.is_real else complex(result)
        
        except Exception as e:
            raise ValueError(f"Error evaluating expression '{expression}': {str(e)}")
    
    def _preprocess_expression(self, expression):
        """Preprocess expression to handle common mathematical notation."""
        # Replace common mathematical operations
        processed = expression.replace('^', '**')  # Power operation
        processed = processed.replace('ln(', 'log(')  # Natural logarithm
        
        # Handle implicit multiplication (e.g., 2x -> 2*x)
        processed = re.sub(r'(\d)([a-zA-Z])', r'\1*\2', processed)
        processed = re.sub(r'([a-zA-Z])(\d)', r'\1*\2', processed)
        
        return processed
    
    def solve_equation(self, equation, variable):
        """Solve an equation for a specific variable."""
        try:
            # Split equation by '='
            if '=' not in equation:
                raise ValueError("Equation must contain '=' sign")
            
            left, right = equation.split('=', 1)
            
            # Create sympy equation
            var = symbols(variable)
            left_expr = sympify(self._preprocess_expression(left.strip()))
            right_expr = sympify(self._preprocess_expression(right.strip()))
            
            # Solve equation
            solutions = sp.solve(left_expr - right_expr, var)
            
            return [float(sol.evalf()) for sol in solutions if sol.is_real]
        
        except Exception as e:
            raise ValueError(f"Error solving equation '{equation}': {str(e)}")
    
    def calculate_column_statistics(self, data, column):
        """Calculate comprehensive statistics for a data column."""
        if column not in data.columns:
            raise ValueError(f"Column '{column}' not found in data")
        
        series = data[column].dropna()
        
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Column '{column}' is not numeric")
        
        stats = {
            'count': int(len(series)),
            'mean': float(series.mean()),
            'median': float(series.median()),
            'mode': float(series.mode().iloc[0]) if len(series.mode()) > 0 else None,
            'std': float(series.std()),
            'var': float(series.var()),
            'min': float(series.min()),
            'max': float(series.max()),
            'range': float(series.max() - series.min()),
            'q1': float(series.quantile(0.25)),
            'q3': float(series.quantile(0.75)),
            'iqr': float(series.quantile(0.75) - series.quantile(0.25)),
            'skewness': float(series.skew()),
            'kurtosis': float(series.kurtosis())
        }
        
        return stats
    
    def calculate_derived_column(self, data, formula, new_column_name, column_mapping=None):
        """Calculate a new column based on a mathematical formula."""
        try:
            # Create a safe environment for evaluation
            safe_dict = {
                'np': np,
                'sqrt': np.sqrt,
                'sin': np.sin,
                'cos': np.cos,
                'tan': np.tan,
                'log': np.log,
                'exp': np.exp,
                'abs': np.abs,
                'round': np.round,
                'sum': np.sum,
                'mean': np.mean,
                'median': np.median,
                'std': np.std,
                'max': np.max,
                'min': np.min
            }
            
            # Add column data to evaluation environment
            for col in data.columns:
                if column_mapping and col in column_mapping:
                    safe_dict[column_mapping[col]] = data[col].values
                else:
                    # Clean column name for evaluation
                    clean_name = re.sub(r'[^a-zA-Z0-9_]', '_', col)
                    safe_dict[clean_name] = data[col].values
                    safe_dict[col] = data[col].values  # Also use original name if safe
            
            # Evaluate the formula
            result = eval(formula, {"__builtins__": {}}, safe_dict)
            
            # Create new column
            data_copy = data.copy()
            data_copy[new_column_name] = result
            
            return data_copy
        
        except Exception as e:
            raise ValueError(f"Error calculating derived column: {str(e)}")
    
    def calculate_percentage_change(self, data, column, periods=1):
        """Calculate percentage change for a column."""
        if column not in data.columns:
            raise ValueError(f"Column '{column}' not found in data")
        
        series = data[column]
        pct_change = series.pct_change(periods=periods) * 100
        
        return pct_change
    
    def calculate_moving_average(self, data, column, window):
        """Calculate moving average for a column."""
        if column not in data.columns:
            raise ValueError(f"Column '{column}' not found in data")
        
        series = data[column]
        moving_avg = series.rolling(window=window).mean()
        
        return moving_avg
    
    def calculate_correlation_matrix(self, data, columns=None):
        """Calculate correlation matrix for numeric columns."""
        if columns:
            numeric_data = data[columns]
        else:
            numeric_data = data.select_dtypes(include=[np.number])
        
        if len(numeric_data.columns) < 2:
            raise ValueError("Need at least 2 numeric columns for correlation")
        
        correlation_matrix = numeric_data.corr()
        return correlation_matrix
    
    def calculate_z_scores(self, data, column):
        """Calculate z-scores for a column."""
        if column not in data.columns:
            raise ValueError(f"Column '{column}' not found in data")
        
        series = data[column].dropna()
        
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Column '{column}' is not numeric")
        
        z_scores = (series - series.mean()) / series.std()
        return z_scores
    
    def calculate_outlier_bounds(self, data, column, method='iqr'):
        """Calculate outlier bounds using specified method."""
        if column not in data.columns:
            raise ValueError(f"Column '{column}' not found in data")
        
        series = data[column].dropna()
        
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError(f"Column '{column}' is not numeric")
        
        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
        
        elif method == 'zscore':
            mean = series.mean()
            std = series.std()
            lower_bound = mean - 3 * std
            upper_bound = mean + 3 * std
        
        else:
            raise ValueError(f"Unknown outlier detection method: {method}")
        
        return {
            'lower_bound': float(lower_bound),
            'upper_bound': float(upper_bound),
            'outliers': series[(series < lower_bound) | (series > upper_bound)].tolist()
        }
    
    def validate_formula(self, formula, available_columns):
        """Validate if a formula can be evaluated with available columns."""
        try:
            # Extract variable names from formula
            variables = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', formula)
            
            # Check if all variables are available columns or known functions
            unavailable_vars = []
            for var in variables:
                clean_var = re.sub(r'[^a-zA-Z0-9_]', '_', var)
                if (var not in available_columns and 
                    clean_var not in available_columns and
                    var not in self.functions and
                    var not in ['np', 'sqrt', 'sin', 'cos', 'tan', 'log', 'exp', 'abs', 'round', 'sum', 'mean', 'median', 'std', 'max', 'min']):
                    unavailable_vars.append(var)
            
            if unavailable_vars:
                return {
                    'valid': False,
                    'error': f"Unknown variables: {', '.join(unavailable_vars)}",
                    'available_columns': list(available_columns)
                }
            
            return {
                'valid': True,
                'variables_used': list(set(variables)),
                'available_columns': list(available_columns)
            }
        
        except Exception as e:
            return {
                'valid': False,
                'error': str(e),
                'available_columns': list(available_columns)
            }
    
    def calculate_business_metrics(self, data, metric_type, **kwargs):
        """Calculate common business metrics."""
        if metric_type == 'growth_rate':
            # Calculate growth rate between two periods
            column = kwargs.get('column')
            periods = kwargs.get('periods', 1)
            return self.calculate_percentage_change(data, column, periods)
        
        elif metric_type == 'profit_margin':
            # Calculate profit margin: (Revenue - Cost) / Revenue * 100
            revenue_col = kwargs.get('revenue_column')
            cost_col = kwargs.get('cost_column')
            
            if revenue_col not in data.columns or cost_col not in data.columns:
                raise ValueError("Revenue and cost columns must be specified")
            
            profit_margin = ((data[revenue_col] - data[cost_col]) / data[revenue_col]) * 100
            return profit_margin
        
        elif metric_type == 'roi':
            # Calculate Return on Investment: (Gain - Investment) / Investment * 100
            gain_col = kwargs.get('gain_column')
            investment_col = kwargs.get('investment_column')
            
            if gain_col not in data.columns or investment_col not in data.columns:
                raise ValueError("Gain and investment columns must be specified")
            
            roi = ((data[gain_col] - data[investment_col]) / data[investment_col]) * 100
            return roi
        
        else:
            raise ValueError(f"Unknown metric type: {metric_type}")
