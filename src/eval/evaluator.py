"""Comprehensive evaluation framework for inventory optimization models."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from sklearn.metrics import mean_absolute_error, mean_squared_error
import logging

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    
    # Forecasting metrics
    mape: float
    smape: float
    rmse: float
    mae: float
    
    # Business KPIs
    service_level: float
    inventory_turns: float
    stockout_rate: float
    fill_rate: float
    on_time_percentage: float
    
    # Cost metrics
    total_cost: float
    holding_cost: float
    ordering_cost: float
    stockout_cost: float
    
    # Optimization metrics
    objective_value: float
    feasibility: bool
    constraint_violations: int
    solve_time: float


class InventoryEvaluator:
    """Comprehensive evaluator for inventory optimization models."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the evaluator.
        
        Args:
            config: Configuration dictionary with evaluation parameters
        """
        self.config = config
        self.results = {}
    
    def evaluate_forecasting_accuracy(
        self, 
        actual: np.ndarray, 
        predicted: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate forecasting accuracy metrics.
        
        Args:
            actual: Actual demand values
            predicted: Predicted demand values
            
        Returns:
            Dictionary of forecasting metrics
        """
        # Remove any NaN or infinite values
        mask = np.isfinite(actual) & np.isfinite(predicted) & (actual > 0)
        actual_clean = actual[mask]
        predicted_clean = predicted[mask]
        
        if len(actual_clean) == 0:
            logger.warning("No valid data points for forecasting evaluation")
            return {
                'mape': np.nan,
                'smape': np.nan,
                'rmse': np.nan,
                'mae': np.nan
            }
        
        # Calculate metrics
        mae = mean_absolute_error(actual_clean, predicted_clean)
        rmse = np.sqrt(mean_squared_error(actual_clean, predicted_clean))
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((actual_clean - predicted_clean) / actual_clean)) * 100
        
        # SMAPE (Symmetric Mean Absolute Percentage Error)
        smape = np.mean(2 * np.abs(actual_clean - predicted_clean) / 
                       (np.abs(actual_clean) + np.abs(predicted_clean))) * 100
        
        return {
            'mape': mape,
            'smape': smape,
            'rmse': rmse,
            'mae': mae
        }
    
    def evaluate_service_level(
        self, 
        inventory_levels: np.ndarray, 
        demand: np.ndarray,
        lead_time: int = 1
    ) -> Dict[str, float]:
        """Evaluate service level metrics.
        
        Args:
            inventory_levels: Inventory levels over time
            demand: Demand over time
            lead_time: Lead time in periods
            
        Returns:
            Dictionary of service level metrics
        """
        if len(inventory_levels) != len(demand):
            raise ValueError("Inventory levels and demand must have same length")
        
        # Calculate service level (fraction of periods with sufficient inventory)
        service_levels = []
        stockouts = 0
        total_demand = 0
        
        for i in range(len(demand)):
            if i >= lead_time:
                # Check if inventory at time i-lead_time can satisfy demand at time i
                available_inventory = inventory_levels[i - lead_time]
                required_demand = demand[i]
                
                if available_inventory >= required_demand:
                    service_levels.append(1.0)
                else:
                    service_levels.append(available_inventory / required_demand)
                    stockouts += 1
                
                total_demand += required_demand
        
        avg_service_level = np.mean(service_levels) if service_levels else 0.0
        stockout_rate = stockouts / len(demand) if len(demand) > 0 else 0.0
        
        # Fill rate (percentage of demand satisfied)
        total_satisfied = sum(min(inv, dem) for inv, dem in zip(inventory_levels, demand))
        fill_rate = total_satisfied / total_demand if total_demand > 0 else 0.0
        
        return {
            'service_level': avg_service_level,
            'stockout_rate': stockout_rate,
            'fill_rate': fill_rate
        }
    
    def evaluate_inventory_turns(
        self, 
        cost_of_goods_sold: float, 
        average_inventory_value: float
    ) -> float:
        """Calculate inventory turnover ratio.
        
        Args:
            cost_of_goods_sold: Annual cost of goods sold
            average_inventory_value: Average inventory value
            
        Returns:
            Inventory turnover ratio
        """
        if average_inventory_value == 0:
            return np.inf
        
        return cost_of_goods_sold / average_inventory_value
    
    def evaluate_costs(
        self, 
        inventory_levels: np.ndarray,
        order_quantities: np.ndarray,
        unit_costs: np.ndarray,
        holding_cost_rate: float,
        ordering_cost: float,
        stockout_cost: float
    ) -> Dict[str, float]:
        """Evaluate cost metrics.
        
        Args:
            inventory_levels: Inventory levels over time
            order_quantities: Order quantities over time
            unit_costs: Unit costs
            holding_cost_rate: Annual holding cost rate
            ordering_cost: Cost per order
            stockout_cost: Cost per stockout
            
        Returns:
            Dictionary of cost metrics
        """
        # Holding costs
        avg_inventory_value = np.mean(inventory_levels * unit_costs)
        holding_cost = avg_inventory_value * holding_cost_rate
        
        # Ordering costs
        num_orders = np.sum(order_quantities > 0)
        ordering_cost_total = num_orders * ordering_cost
        
        # Stockout costs (simplified calculation)
        stockouts = np.sum(inventory_levels < 0)
        stockout_cost_total = stockouts * stockout_cost
        
        total_cost = holding_cost + ordering_cost_total + stockout_cost_total
        
        return {
            'total_cost': total_cost,
            'holding_cost': holding_cost,
            'ordering_cost': ordering_cost_total,
            'stockout_cost': stockout_cost_total
        }
    
    def evaluate_optimization_performance(
        self, 
        optimization_result: Any
    ) -> Dict[str, Any]:
        """Evaluate optimization model performance.
        
        Args:
            optimization_result: Result from optimization model
            
        Returns:
            Dictionary of optimization metrics
        """
        metrics = {
            'objective_value': getattr(optimization_result, 'total_cost', np.nan),
            'feasibility': getattr(optimization_result, 'is_optimal', False),
            'solve_time': getattr(optimization_result, 'solve_time', np.nan),
            'gap': getattr(optimization_result, 'gap', np.nan)
        }
        
        # Count constraint violations (simplified)
        metrics['constraint_violations'] = 0
        if hasattr(optimization_result, 'constraint_violations'):
            metrics['constraint_violations'] = optimization_result.constraint_violations
        
        return metrics
    
    def comprehensive_evaluation(
        self, 
        model_results: Dict[str, Any],
        actual_data: Dict[str, np.ndarray]
    ) -> EvaluationMetrics:
        """Perform comprehensive evaluation of inventory optimization model.
        
        Args:
            model_results: Results from the optimization model
            actual_data: Actual demand and inventory data
            
        Returns:
            EvaluationMetrics object with all metrics
        """
        # Forecasting evaluation
        if 'predicted_demand' in model_results and 'actual_demand' in actual_data:
            forecast_metrics = self.evaluate_forecasting_accuracy(
                actual_data['actual_demand'],
                model_results['predicted_demand']
            )
        else:
            forecast_metrics = {'mape': np.nan, 'smape': np.nan, 'rmse': np.nan, 'mae': np.nan}
        
        # Service level evaluation
        if 'inventory_levels' in model_results and 'demand' in actual_data:
            service_metrics = self.evaluate_service_level(
                model_results['inventory_levels'],
                actual_data['demand']
            )
        else:
            service_metrics = {'service_level': np.nan, 'stockout_rate': np.nan, 'fill_rate': np.nan}
        
        # Cost evaluation
        if all(key in model_results for key in ['inventory_levels', 'order_quantities', 'unit_costs']):
            cost_metrics = self.evaluate_costs(
                model_results['inventory_levels'],
                model_results['order_quantities'],
                model_results['unit_costs'],
                self.config.get('holding_cost_rate', 0.2),
                self.config.get('ordering_cost', 100),
                self.config.get('stockout_cost', 50)
            )
        else:
            cost_metrics = {'total_cost': np.nan, 'holding_cost': np.nan, 
                          'ordering_cost': np.nan, 'stockout_cost': np.nan}
        
        # Optimization evaluation
        if 'optimization_result' in model_results:
            opt_metrics = self.evaluate_optimization_performance(
                model_results['optimization_result']
            )
        else:
            opt_metrics = {'objective_value': np.nan, 'feasibility': False, 
                         'constraint_violations': 0, 'solve_time': np.nan}
        
        # Calculate inventory turns
        if 'cost_of_goods_sold' in model_results and 'average_inventory_value' in model_results:
            inventory_turns = self.evaluate_inventory_turns(
                model_results['cost_of_goods_sold'],
                model_results['average_inventory_value']
            )
        else:
            inventory_turns = np.nan
        
        return EvaluationMetrics(
            # Forecasting metrics
            mape=forecast_metrics['mape'],
            smape=forecast_metrics['smape'],
            rmse=forecast_metrics['rmse'],
            mae=forecast_metrics['mae'],
            
            # Business KPIs
            service_level=service_metrics['service_level'],
            inventory_turns=inventory_turns,
            stockout_rate=service_metrics['stockout_rate'],
            fill_rate=service_metrics['fill_rate'],
            on_time_percentage=np.nan,  # Would need delivery data
            
            # Cost metrics
            total_cost=cost_metrics['total_cost'],
            holding_cost=cost_metrics['holding_cost'],
            ordering_cost=cost_metrics['ordering_cost'],
            stockout_cost=cost_metrics['stockout_cost'],
            
            # Optimization metrics
            objective_value=opt_metrics['objective_value'],
            feasibility=opt_metrics['feasibility'],
            constraint_violations=opt_metrics['constraint_violations'],
            solve_time=opt_metrics['solve_time']
        )


class ModelComparison:
    """Compare multiple inventory optimization models."""
    
    def __init__(self):
        """Initialize the model comparison."""
        self.results = {}
        self.evaluator = InventoryEvaluator({})
    
    def add_model_result(self, model_name: str, results: Dict[str, Any]) -> None:
        """Add model results for comparison.
        
        Args:
            model_name: Name of the model
            results: Model results dictionary
        """
        self.results[model_name] = results
    
    def compare_models(self, actual_data: Dict[str, np.ndarray]) -> pd.DataFrame:
        """Compare all models and return comparison DataFrame.
        
        Args:
            actual_data: Actual demand and inventory data
            
        Returns:
            DataFrame with model comparison results
        """
        comparison_data = []
        
        for model_name, results in self.results.items():
            metrics = self.evaluator.comprehensive_evaluation(results, actual_data)
            
            comparison_data.append({
                'model_name': model_name,
                'mape': metrics.mape,
                'smape': metrics.smape,
                'rmse': metrics.rmse,
                'service_level': metrics.service_level,
                'inventory_turns': metrics.inventory_turns,
                'stockout_rate': metrics.stockout_rate,
                'total_cost': metrics.total_cost,
                'feasibility': metrics.feasibility,
                'solve_time': metrics.solve_time
            })
        
        return pd.DataFrame(comparison_data)
    
    def generate_leaderboard(self, actual_data: Dict[str, np.ndarray]) -> pd.DataFrame:
        """Generate model leaderboard with rankings.
        
        Args:
            actual_data: Actual demand and inventory data
            
        Returns:
            DataFrame with model rankings
        """
        comparison_df = self.compare_models(actual_data)
        
        # Define metrics and their optimization direction
        metrics_config = {
            'mape': 'minimize',
            'smape': 'minimize', 
            'rmse': 'minimize',
            'service_level': 'maximize',
            'inventory_turns': 'maximize',
            'stockout_rate': 'minimize',
            'total_cost': 'minimize',
            'solve_time': 'minimize'
        }
        
        # Calculate rankings for each metric
        rankings = comparison_df.copy()
        
        for metric, direction in metrics_config.items():
            if metric in comparison_df.columns:
                if direction == 'minimize':
                    rankings[f'{metric}_rank'] = comparison_df[metric].rank(ascending=True)
                else:
                    rankings[f'{metric}_rank'] = comparison_df[metric].rank(ascending=False)
        
        # Calculate overall score (average rank)
        rank_columns = [col for col in rankings.columns if col.endswith('_rank')]
        rankings['overall_score'] = rankings[rank_columns].mean(axis=1)
        rankings['overall_rank'] = rankings['overall_score'].rank(ascending=True)
        
        return rankings.sort_values('overall_rank')


class AblationStudy:
    """Perform ablation studies on inventory optimization models."""
    
    def __init__(self, base_model, config: Dict[str, Any]):
        """Initialize ablation study.
        
        Args:
            base_model: Base model instance
            config: Configuration dictionary
        """
        self.base_model = base_model
        self.config = config
        self.results = {}
    
    def run_ablation_study(
        self, 
        test_data: Dict[str, Any],
        ablation_configs: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """Run ablation study with different configurations.
        
        Args:
            test_data: Test dataset
            ablation_configs: List of configuration variations
            
        Returns:
            DataFrame with ablation study results
        """
        results = []
        
        # Run base model
        base_result = self._run_model(self.base_model, test_data, self.config)
        results.append({
            'configuration': 'base',
            'description': 'Base configuration',
            **base_result
        })
        
        # Run ablation variations
        for i, ablation_config in enumerate(ablation_configs):
            config_name = ablation_config.get('name', f'ablation_{i}')
            description = ablation_config.get('description', f'Ablation {i}')
            
            # Merge with base config
            test_config = {**self.config, **ablation_config}
            
            result = self._run_model(self.base_model, test_data, test_config)
            results.append({
                'configuration': config_name,
                'description': description,
                **result
            })
        
        return pd.DataFrame(results)
    
    def _run_model(self, model, test_data: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, float]:
        """Run model with given configuration.
        
        Args:
            model: Model instance
            test_data: Test data
            config: Configuration
            
        Returns:
            Dictionary with model results
        """
        try:
            # This would be implemented based on the specific model type
            # For now, return placeholder results
            return {
                'total_cost': np.random.uniform(1000, 5000),
                'service_level': np.random.uniform(0.8, 0.99),
                'solve_time': np.random.uniform(1, 10)
            }
        except Exception as e:
            logger.error(f"Error running model: {e}")
            return {
                'total_cost': np.nan,
                'service_level': np.nan,
                'solve_time': np.nan
            }


if __name__ == "__main__":
    # Example usage
    evaluator = InventoryEvaluator({
        'holding_cost_rate': 0.2,
        'ordering_cost': 100,
        'stockout_cost': 50
    })
    
    # Test forecasting evaluation
    actual = np.array([100, 120, 90, 110, 130])
    predicted = np.array([95, 125, 85, 115, 135])
    
    forecast_metrics = evaluator.evaluate_forecasting_accuracy(actual, predicted)
    print("Forecasting Metrics:")
    for metric, value in forecast_metrics.items():
        print(f"  {metric}: {value:.2f}")
