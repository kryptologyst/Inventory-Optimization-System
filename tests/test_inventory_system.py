"""Tests for the inventory optimization system."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from models.eoq import EOQModel, EOQResult
from models.advanced_optimization import NewsvendorModel, NewsvendorResult
from data.generator import InventoryDataGenerator, InventoryItem
from eval.evaluator import InventoryEvaluator
from utils.helpers import calculate_business_metrics, format_currency, format_percentage


class TestEOQModel:
    """Test cases for EOQ model."""
    
    def test_eoq_initialization(self):
        """Test EOQ model initialization."""
        model = EOQModel(
            annual_demand=1200,
            ordering_cost=100,
            holding_cost=2
        )
        
        assert model.annual_demand == 1200
        assert model.ordering_cost == 100
        assert model.holding_cost == 2
    
    def test_eoq_calculation(self):
        """Test EOQ calculation."""
        model = EOQModel(
            annual_demand=1200,
            ordering_cost=100,
            holding_cost=2
        )
        
        result = model.calculate_eoq()
        
        # EOQ formula: sqrt((2 * D * S) / H)
        expected_eoq = np.sqrt((2 * 1200 * 100) / 2)
        assert abs(result.optimal_order_quantity - expected_eoq) < 0.01
        
        # Check that total cost is calculated correctly
        assert result.total_annual_cost > 0
        assert result.annual_ordering_cost > 0
        assert result.annual_holding_cost > 0
    
    def test_eoq_validation(self):
        """Test EOQ model validation."""
        # Test negative demand
        with pytest.raises(ValueError):
            EOQModel(annual_demand=-100, ordering_cost=100, holding_cost=2)
        
        # Test negative ordering cost
        with pytest.raises(ValueError):
            EOQModel(annual_demand=1200, ordering_cost=-50, holding_cost=2)
        
        # Test invalid service level
        with pytest.raises(ValueError):
            EOQModel(annual_demand=1200, ordering_cost=100, holding_cost=2, service_level=1.5)
    
    def test_eoq_sensitivity_analysis(self):
        """Test EOQ sensitivity analysis."""
        model = EOQModel(
            annual_demand=1200,
            ordering_cost=100,
            holding_cost=2
        )
        
        sensitivity = model.sensitivity_analysis()
        
        assert isinstance(sensitivity, pd.DataFrame)
        assert len(sensitivity) > 0
        assert 'parameter' in sensitivity.columns
        assert 'total_cost' in sensitivity.columns


class TestNewsvendorModel:
    """Test cases for Newsvendor model."""
    
    def test_newsvendor_initialization(self):
        """Test Newsvendor model initialization."""
        model = NewsvendorModel(
            demand_mean=100,
            demand_std=20,
            unit_cost=10,
            selling_price=15
        )
        
        assert model.demand_mean == 100
        assert model.demand_std == 20
        assert model.unit_cost == 10
        assert model.selling_price == 15
    
    def test_newsvendor_calculation(self):
        """Test Newsvendor calculation."""
        model = NewsvendorModel(
            demand_mean=100,
            demand_std=20,
            unit_cost=10,
            selling_price=15,
            salvage_value=5
        )
        
        result = model.calculate_optimal_order()
        
        assert isinstance(result, NewsvendorResult)
        assert result.optimal_order_quantity > 0
        assert 0 <= result.service_level <= 1
        assert 0 <= result.stockout_probability <= 1
        assert 0 <= result.overstock_probability <= 1
    
    def test_newsvendor_validation(self):
        """Test Newsvendor model validation."""
        # Test negative demand mean
        with pytest.raises(ValueError):
            NewsvendorModel(demand_mean=-50, demand_std=20, unit_cost=10, selling_price=15)
        
        # Test unit cost >= selling price
        with pytest.raises(ValueError):
            NewsvendorModel(demand_mean=100, demand_std=20, unit_cost=15, selling_price=10)
        
        # Test salvage value > selling price
        with pytest.raises(ValueError):
            NewsvendorModel(demand_mean=100, demand_std=20, unit_cost=10, selling_price=15, salvage_value=20)


class TestInventoryDataGenerator:
    """Test cases for data generator."""
    
    def test_data_generator_initialization(self):
        """Test data generator initialization."""
        generator = InventoryDataGenerator(random_seed=42)
        assert generator.random_seed == 42
    
    def test_generate_items(self):
        """Test item generation."""
        generator = InventoryDataGenerator(random_seed=42)
        items = generator.generate_items(num_items=10)
        
        assert len(items) == 10
        assert all(isinstance(item, InventoryItem) for item in items)
        
        # Check that all items have required attributes
        for item in items:
            assert hasattr(item, 'item_id')
            assert hasattr(item, 'name')
            assert hasattr(item, 'category')
            assert hasattr(item, 'unit_cost')
            assert hasattr(item, 'holding_cost_rate')
            assert hasattr(item, 'ordering_cost')
    
    def test_generate_demand_history(self):
        """Test demand history generation."""
        generator = InventoryDataGenerator(random_seed=42)
        items = generator.generate_items(num_items=5)
        
        from datetime import datetime, timedelta
        start_date = datetime.now() - timedelta(days=30)
        demand_history = generator.generate_demand_history(items, start_date, days=30)
        
        assert isinstance(demand_history, pd.DataFrame)
        assert len(demand_history) == 5 * 30  # 5 items * 30 days
        assert 'date' in demand_history.columns
        assert 'item_id' in demand_history.columns
        assert 'demand' in demand_history.columns


class TestInventoryEvaluator:
    """Test cases for inventory evaluator."""
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        config = {'holding_cost_rate': 0.2, 'ordering_cost': 100}
        evaluator = InventoryEvaluator(config)
        assert evaluator.config == config
    
    def test_forecasting_accuracy(self):
        """Test forecasting accuracy evaluation."""
        evaluator = InventoryEvaluator({})
        
        actual = np.array([100, 120, 90, 110, 130])
        predicted = np.array([95, 125, 85, 115, 135])
        
        metrics = evaluator.evaluate_forecasting_accuracy(actual, predicted)
        
        assert 'mape' in metrics
        assert 'smape' in metrics
        assert 'rmse' in metrics
        assert 'mae' in metrics
        
        # All metrics should be non-negative
        for metric, value in metrics.items():
            assert value >= 0
    
    def test_service_level_evaluation(self):
        """Test service level evaluation."""
        evaluator = InventoryEvaluator({})
        
        inventory_levels = np.array([100, 80, 60, 40, 20])
        demand = np.array([20, 20, 20, 20, 20])
        
        metrics = evaluator.evaluate_service_level(inventory_levels, demand)
        
        assert 'service_level' in metrics
        assert 'stockout_rate' in metrics
        assert 'fill_rate' in metrics
        
        # Service level should be between 0 and 1
        assert 0 <= metrics['service_level'] <= 1
        assert 0 <= metrics['stockout_rate'] <= 1
        assert 0 <= metrics['fill_rate'] <= 1


class TestHelperFunctions:
    """Test cases for helper functions."""
    
    def test_calculate_business_metrics(self):
        """Test business metrics calculation."""
        inventory_levels = np.array([100, 80, 60, 40, 20])
        demand = np.array([20, 20, 20, 20, 20])
        costs = {'holding_cost_rate': 0.2, 'ordering_cost': 100, 'stockout_cost': 50}
        
        metrics = calculate_business_metrics(inventory_levels, demand, costs)
        
        assert 'service_level' in metrics
        assert 'fill_rate' in metrics
        assert 'stockout_rate' in metrics
        assert 'inventory_turns' in metrics
        
        # All metrics should be non-negative
        for metric, value in metrics.items():
            assert value >= 0
    
    def test_format_currency(self):
        """Test currency formatting."""
        assert format_currency(1234.56) == "$1,234.56"
        assert format_currency(0) == "$0.00"
        assert format_currency(1234.56, "EUR") == "1,234.56 EUR"
    
    def test_format_percentage(self):
        """Test percentage formatting."""
        assert format_percentage(0.95) == "95.0%"
        assert format_percentage(0.1234, 2) == "12.34%"
        assert format_percentage(1.0) == "100.0%"


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_eoq(self):
        """Test end-to-end EOQ workflow."""
        # Generate data
        generator = InventoryDataGenerator(random_seed=42)
        items = generator.generate_items(num_items=5)
        
        # Create EOQ model
        model = EOQModel(
            annual_demand=1200,
            ordering_cost=100,
            holding_cost=2
        )
        
        # Calculate EOQ
        result = model.calculate_eoq()
        
        # Evaluate results
        evaluator = InventoryEvaluator({'holding_cost_rate': 0.2})
        
        # Simulate inventory levels
        simulation = model.simulate_inventory_levels(days=30)
        
        assert len(simulation) > 0
        assert 'inventory_level' in simulation.columns
        assert 'reorder_point' in simulation.columns
    
    def test_model_comparison(self):
        """Test model comparison functionality."""
        from eval.evaluator import ModelComparison
        
        comparison = ModelComparison()
        
        # Add sample results
        sample_results = {
            'predicted_demand': np.random.poisson(100, 50),
            'inventory_levels': np.random.uniform(50, 200, 50),
            'order_quantities': np.random.poisson(50, 50),
            'unit_costs': np.random.uniform(10, 50, 50),
            'cost_of_goods_sold': 10000,
            'average_inventory_value': 5000
        }
        
        comparison.add_model_result("Test Model", sample_results)
        
        actual_data = {
            'actual_demand': np.random.poisson(100, 50),
            'demand': np.random.poisson(100, 50)
        }
        
        comparison_df = comparison.compare_models(actual_data)
        
        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == 1
        assert 'model_name' in comparison_df.columns


if __name__ == "__main__":
    pytest.main([__file__])
