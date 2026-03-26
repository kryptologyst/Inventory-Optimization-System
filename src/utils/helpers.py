"""Utility functions for the inventory optimization system."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def set_random_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    logger.info(f"Random seed set to {seed}")


def calculate_business_metrics(
    inventory_levels: np.ndarray,
    demand: np.ndarray,
    costs: Dict[str, float]
) -> Dict[str, float]:
    """Calculate key business metrics.
    
    Args:
        inventory_levels: Inventory levels over time
        demand: Demand over time
        costs: Dictionary of cost parameters
        
    Returns:
        Dictionary of business metrics
    """
    # Service level
    service_level = np.mean(inventory_levels >= demand)
    
    # Fill rate
    total_demand = np.sum(demand)
    total_satisfied = np.sum(np.minimum(inventory_levels, demand))
    fill_rate = total_satisfied / total_demand if total_demand > 0 else 0
    
    # Stockout rate
    stockouts = np.sum(inventory_levels < demand)
    stockout_rate = stockouts / len(demand) if len(demand) > 0 else 0
    
    # Inventory turnover (simplified)
    avg_inventory = np.mean(inventory_levels)
    inventory_turns = total_demand / avg_inventory if avg_inventory > 0 else 0
    
    return {
        'service_level': service_level,
        'fill_rate': fill_rate,
        'stockout_rate': stockout_rate,
        'inventory_turns': inventory_turns,
        'avg_inventory': avg_inventory
    }


def validate_data_quality(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate data quality and completeness.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        
    Returns:
        True if data is valid, False otherwise
    """
    # Check required columns
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        return False
    
    # Check for null values
    null_counts = df[required_columns].isnull().sum()
    if null_counts.sum() > 0:
        logger.warning(f"Null values found: {null_counts.to_dict()}")
    
    # Check for negative values where they shouldn't be
    numeric_columns = df[required_columns].select_dtypes(include=[np.number]).columns
    negative_values = (df[numeric_columns] < 0).sum()
    if negative_values.sum() > 0:
        logger.warning(f"Negative values found: {negative_values.to_dict()}")
    
    return True


def format_currency(amount: float, currency: str = "USD") -> str:
    """Format currency amount for display.
    
    Args:
        amount: Amount to format
        currency: Currency code
        
    Returns:
        Formatted currency string
    """
    if currency == "USD":
        return f"${amount:,.2f}"
    else:
        return f"{amount:,.2f} {currency}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format percentage for display.
    
    Args:
        value: Value to format (0-1 range)
        decimals: Number of decimal places
        
    Returns:
        Formatted percentage string
    """
    return f"{value * 100:.{decimals}f}%"


def create_summary_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Create summary statistics for a DataFrame.
    
    Args:
        df: DataFrame to summarize
        
    Returns:
        Dictionary of summary statistics
    """
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'null_counts': df.isnull().sum().to_dict(),
        'numeric_summary': {}
    }
    
    # Numeric columns summary
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    if len(numeric_columns) > 0:
        summary['numeric_summary'] = df[numeric_columns].describe().to_dict()
    
    return summary


def calculate_cost_breakdown(
    inventory_levels: np.ndarray,
    order_quantities: np.ndarray,
    unit_costs: np.ndarray,
    holding_cost_rate: float,
    ordering_cost: float,
    stockout_cost: float
) -> Dict[str, float]:
    """Calculate detailed cost breakdown.
    
    Args:
        inventory_levels: Inventory levels over time
        order_quantities: Order quantities over time
        unit_costs: Unit costs
        holding_cost_rate: Annual holding cost rate
        ordering_cost: Cost per order
        stockout_cost: Cost per stockout
        
    Returns:
        Dictionary of cost breakdown
    """
    # Holding costs
    avg_inventory_value = np.mean(inventory_levels * unit_costs)
    holding_cost = avg_inventory_value * holding_cost_rate
    
    # Ordering costs
    num_orders = np.sum(order_quantities > 0)
    ordering_cost_total = num_orders * ordering_cost
    
    # Stockout costs
    stockouts = np.sum(inventory_levels < 0)
    stockout_cost_total = stockouts * stockout_cost
    
    # Total cost
    total_cost = holding_cost + ordering_cost_total + stockout_cost_total
    
    return {
        'holding_cost': holding_cost,
        'ordering_cost': ordering_cost_total,
        'stockout_cost': stockout_cost_total,
        'total_cost': total_cost,
        'avg_inventory_value': avg_inventory_value,
        'num_orders': num_orders,
        'num_stockouts': stockouts
    }


def generate_time_series_features(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    group_col: Optional[str] = None
) -> pd.DataFrame:
    """Generate time series features for forecasting.
    
    Args:
        df: DataFrame with time series data
        date_col: Name of date column
        value_col: Name of value column
        group_col: Optional grouping column
        
    Returns:
        DataFrame with additional time series features
    """
    df_features = df.copy()
    
    # Ensure date column is datetime
    df_features[date_col] = pd.to_datetime(df_features[date_col])
    
    # Sort by date
    df_features = df_features.sort_values(date_col)
    
    # Generate time features
    df_features['year'] = df_features[date_col].dt.year
    df_features['month'] = df_features[date_col].dt.month
    df_features['day_of_year'] = df_features[date_col].dt.dayofyear
    df_features['day_of_week'] = df_features[date_col].dt.dayofweek
    df_features['is_weekend'] = df_features['day_of_week'].isin([5, 6])
    
    # Lag features
    if group_col:
        df_features[f'{value_col}_lag1'] = df_features.groupby(group_col)[value_col].shift(1)
        df_features[f'{value_col}_lag7'] = df_features.groupby(group_col)[value_col].shift(7)
        df_features[f'{value_col}_lag30'] = df_features.groupby(group_col)[value_col].shift(30)
        
        # Rolling statistics
        df_features[f'{value_col}_rolling_7'] = (
            df_features.groupby(group_col)[value_col].rolling(7).mean().reset_index(0, drop=True)
        )
        df_features[f'{value_col}_rolling_30'] = (
            df_features.groupby(group_col)[value_col].rolling(30).mean().reset_index(0, drop=True)
        )
    else:
        df_features[f'{value_col}_lag1'] = df_features[value_col].shift(1)
        df_features[f'{value_col}_lag7'] = df_features[value_col].shift(7)
        df_features[f'{value_col}_lag30'] = df_features[value_col].shift(30)
        
        # Rolling statistics
        df_features[f'{value_col}_rolling_7'] = df_features[value_col].rolling(7).mean()
        df_features[f'{value_col}_rolling_30'] = df_features[value_col].rolling(30).mean()
    
    return df_features


def detect_anomalies(
    values: np.ndarray,
    method: str = 'iqr',
    threshold: float = 1.5
) -> np.ndarray:
    """Detect anomalies in time series data.
    
    Args:
        values: Array of values to analyze
        method: Method for anomaly detection ('iqr', 'zscore', 'isolation')
        threshold: Threshold for anomaly detection
        
    Returns:
        Boolean array indicating anomalies
    """
    if method == 'iqr':
        Q1 = np.percentile(values, 25)
        Q3 = np.percentile(values, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        return (values < lower_bound) | (values > upper_bound)
    
    elif method == 'zscore':
        z_scores = np.abs((values - np.mean(values)) / np.std(values))
        return z_scores > threshold
    
    else:
        logger.warning(f"Unknown anomaly detection method: {method}")
        return np.zeros(len(values), dtype=bool)


def optimize_parameters(
    objective_function,
    parameter_bounds: Dict[str, Tuple[float, float]],
    method: str = 'grid_search',
    max_iterations: int = 100
) -> Dict[str, float]:
    """Optimize parameters using various methods.
    
    Args:
        objective_function: Function to optimize
        parameter_bounds: Dictionary of parameter bounds
        method: Optimization method
        max_iterations: Maximum number of iterations
        
    Returns:
        Dictionary of optimized parameters
    """
    if method == 'grid_search':
        # Simple grid search (for demonstration)
        best_params = {}
        best_score = float('inf')
        
        # Generate parameter combinations
        param_names = list(parameter_bounds.keys())
        param_values = [np.linspace(bounds[0], bounds[1], 10) 
                      for bounds in parameter_bounds.values()]
        
        for i in range(min(max_iterations, 100)):  # Limit iterations
            params = {}
            for j, name in enumerate(param_names):
                params[name] = np.random.choice(param_values[j])
            
            try:
                score = objective_function(params)
                if score < best_score:
                    best_score = score
                    best_params = params.copy()
            except Exception as e:
                logger.warning(f"Error evaluating parameters {params}: {e}")
                continue
        
        return best_params
    
    else:
        logger.warning(f"Unknown optimization method: {method}")
        return {}


def create_performance_report(
    metrics: Dict[str, float],
    model_name: str = "Model"
) -> str:
    """Create a formatted performance report.
    
    Args:
        metrics: Dictionary of performance metrics
        model_name: Name of the model
        
    Returns:
        Formatted report string
    """
    report = f"\n{'='*50}\n"
    report += f"{model_name} Performance Report\n"
    report += f"{'='*50}\n"
    
    # Group metrics by category
    forecasting_metrics = ['mape', 'smape', 'rmse', 'mae']
    business_metrics = ['service_level', 'fill_rate', 'stockout_rate', 'inventory_turns']
    cost_metrics = ['total_cost', 'holding_cost', 'ordering_cost', 'stockout_cost']
    
    categories = {
        'Forecasting Metrics': forecasting_metrics,
        'Business KPIs': business_metrics,
        'Cost Analysis': cost_metrics
    }
    
    for category, metric_list in categories.items():
        report += f"\n{category}:\n"
        report += "-" * len(category) + "\n"
        
        for metric in metric_list:
            if metric in metrics:
                value = metrics[metric]
                if 'rate' in metric or 'level' in metric:
                    report += f"  {metric.replace('_', ' ').title()}: {format_percentage(value)}\n"
                elif 'cost' in metric:
                    report += f"  {metric.replace('_', ' ').title()}: {format_currency(value)}\n"
                else:
                    report += f"  {metric.replace('_', ' ').title()}: {value:.3f}\n"
    
    report += f"\n{'='*50}\n"
    
    return report


if __name__ == "__main__":
    # Example usage
    print("Utility functions for inventory optimization system")
    
    # Test currency formatting
    print(f"Currency formatting: {format_currency(1234.56)}")
    
    # Test percentage formatting
    print(f"Percentage formatting: {format_percentage(0.95)}")
    
    # Test business metrics
    inventory = np.array([100, 80, 60, 40, 20])
    demand = np.array([20, 20, 20, 20, 20])
    costs = {'holding_cost_rate': 0.2, 'ordering_cost': 100, 'stockout_cost': 50}
    
    metrics = calculate_business_metrics(inventory, demand, costs)
    print(f"Business metrics: {metrics}")
