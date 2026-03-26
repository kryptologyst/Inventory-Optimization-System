"""Main script for running the inventory optimization system."""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data.generator import generate_synthetic_dataset
from models.eoq import EOQModel, calculate_eoq_from_dataframe
from models.advanced_optimization import NewsvendorModel, InventoryOptimizationSuite
from eval.evaluator import InventoryEvaluator, ModelComparison

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to demonstrate the inventory optimization system."""
    
    print("=" * 60)
    print("INVENTORY OPTIMIZATION SYSTEM")
    print("=" * 60)
    print()
    
    # Generate synthetic data
    print("Generating synthetic dataset...")
    data = generate_synthetic_dataset(num_items=20, days=180, random_seed=42)
    
    print(f"Generated datasets:")
    for name, df in data.items():
        print(f"  - {name}: {df.shape}")
    print()
    
    # EOQ Analysis
    print("Running EOQ Analysis...")
    print("-" * 30)
    
    # Calculate EOQ for all items
    items_with_demand = data['current_inventory'].copy()
    items_with_demand['annual_demand'] = items_with_demand['current_stock'] * 12  # Rough estimate
    items_with_demand['holding_cost'] = items_with_demand['unit_cost'] * items_with_demand['holding_cost_rate']
    
    eoq_results = calculate_eoq_from_dataframe(
        items_with_demand,
        demand_col='annual_demand',
        ordering_cost_col='ordering_cost',
        holding_cost_col='holding_cost',
        lead_time_col='lead_time_days'
    )
    
    print("EOQ Results (Top 5 items):")
    print(eoq_results.head().to_string(index=False))
    print()
    
    # Newsvendor Analysis
    print("Running Newsvendor Analysis...")
    print("-" * 30)
    
    # Sample item for Newsvendor analysis
    sample_item = items_with_demand.iloc[0]
    demand_mean = sample_item['annual_demand'] / 365
    demand_std = demand_mean * 0.3  # Assume 30% coefficient of variation
    
    newsvendor = NewsvendorModel(
        demand_mean=demand_mean,
        demand_std=demand_std,
        unit_cost=sample_item['unit_cost'],
        selling_price=sample_item['unit_cost'] * 1.5,  # 50% markup
        salvage_value=sample_item['unit_cost'] * 0.5
    )
    
    newsvendor_result = newsvendor.calculate_optimal_order()
    
    print(f"Newsvendor Results for {sample_item['item_id']}:")
    print(f"  Optimal Order Quantity: {newsvendor_result.optimal_order_quantity:.2f}")
    print(f"  Expected Profit: ${newsvendor_result.expected_profit:.2f}")
    print(f"  Service Level: {newsvendor_result.service_level:.1%}")
    print(f"  Critical Ratio: {newsvendor_result.critical_ratio:.3f}")
    print()
    
    # Model Comparison
    print("Running Model Comparison...")
    print("-" * 30)
    
    comparison = ModelComparison()
    
    # Add sample results for comparison
    sample_actual_data = {
        'actual_demand': data['demand_history']['demand'].values[:100],
        'demand': data['demand_history']['demand'].values[:100]
    }
    
    # EOQ results
    eoq_model_results = {
        'predicted_demand': data['demand_history']['demand'].values[:100],
        'inventory_levels': eoq_results['optimal_order_quantity'].values[:100],
        'order_quantities': eoq_results['optimal_order_quantity'].values[:100],
        'unit_costs': items_with_demand['unit_cost'].values[:100],
        'cost_of_goods_sold': eoq_results['total_annual_cost'].sum(),
        'average_inventory_value': (eoq_results['optimal_order_quantity'] * items_with_demand['unit_cost']).mean()
    }
    
    comparison.add_model_result("EOQ", eoq_model_results)
    
    # Newsvendor results
    newsvendor_model_results = {
        'predicted_demand': data['demand_history']['demand'].values[:100],
        'inventory_levels': np.full(100, newsvendor_result.optimal_order_quantity),
        'order_quantities': np.full(100, newsvendor_result.optimal_order_quantity),
        'unit_costs': np.full(100, sample_item['unit_cost']),
        'cost_of_goods_sold': newsvendor_result.expected_profit * 365,
        'average_inventory_value': newsvendor_result.optimal_order_quantity * sample_item['unit_cost']
    }
    
    comparison.add_model_result("Newsvendor", newsvendor_model_results)
    
    # Generate comparison
    comparison_df = comparison.compare_models(sample_actual_data)
    
    print("Model Comparison Results:")
    print(comparison_df.to_string(index=False))
    print()
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"✓ Generated synthetic dataset with {len(data['items_catalog'])} items")
    print(f"✓ Calculated EOQ for {len(eoq_results)} items")
    print(f"✓ Analyzed Newsvendor model for single-period optimization")
    print(f"✓ Compared {len(comparison.results)} models across multiple metrics")
    print()
    print("To run the interactive demo:")
    print("  streamlit run src/demo/app.py")
    print()
    print("⚠️  DISCLAIMER: This is a research/educational tool only.")
    print("   Do not use for automated business decisions without human review.")


if __name__ == "__main__":
    main()
