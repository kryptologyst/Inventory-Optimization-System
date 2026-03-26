"""Modern EOQ (Economic Order Quantity) model implementation."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class EOQResult:
    """Results from EOQ calculation."""
    
    optimal_order_quantity: float
    annual_ordering_cost: float
    annual_holding_cost: float
    total_annual_cost: float
    number_of_orders: float
    cycle_time_days: float
    reorder_point: float
    service_level: float


class EOQModel:
    """Economic Order Quantity model for inventory optimization."""
    
    def __init__(
        self,
        annual_demand: float,
        ordering_cost: float,
        holding_cost: float,
        lead_time_days: int = 0,
        safety_stock: float = 0,
        service_level: float = 0.95
    ):
        """Initialize EOQ model.
        
        Args:
            annual_demand: Annual demand in units
            ordering_cost: Cost per order
            holding_cost: Annual holding cost per unit
            lead_time_days: Lead time in days
            safety_stock: Safety stock level
            service_level: Desired service level (0-1)
        """
        self.annual_demand = annual_demand
        self.ordering_cost = ordering_cost
        self.holding_cost = holding_cost
        self.lead_time_days = lead_time_days
        self.safety_stock = safety_stock
        self.service_level = service_level
        
        # Validate inputs
        if annual_demand <= 0:
            raise ValueError("Annual demand must be positive")
        if ordering_cost < 0:
            raise ValueError("Ordering cost must be non-negative")
        if holding_cost < 0:
            raise ValueError("Holding cost must be non-negative")
        if not 0 <= service_level <= 1:
            raise ValueError("Service level must be between 0 and 1")
    
    def calculate_eoq(self) -> EOQResult:
        """Calculate optimal order quantity using EOQ formula.
        
        Returns:
            EOQResult with all calculated values
        """
        # EOQ formula: sqrt((2 * D * S) / H)
        optimal_order_quantity = np.sqrt(
            (2 * self.annual_demand * self.ordering_cost) / self.holding_cost
        )
        
        # Calculate derived metrics
        number_of_orders = self.annual_demand / optimal_order_quantity
        annual_ordering_cost = number_of_orders * self.ordering_cost
        average_inventory = optimal_order_quantity / 2
        annual_holding_cost = average_inventory * self.holding_cost
        total_annual_cost = annual_ordering_cost + annual_holding_cost
        
        # Cycle time in days
        cycle_time_days = 365 / number_of_orders
        
        # Reorder point calculation
        daily_demand = self.annual_demand / 365
        reorder_point = daily_demand * self.lead_time_days + self.safety_stock
        
        return EOQResult(
            optimal_order_quantity=optimal_order_quantity,
            annual_ordering_cost=annual_ordering_cost,
            annual_holding_cost=annual_holding_cost,
            total_annual_cost=total_annual_cost,
            number_of_orders=number_of_orders,
            cycle_time_days=cycle_time_days,
            reorder_point=reorder_point,
            service_level=self.service_level
        )
    
    def sensitivity_analysis(
        self, 
        demand_range: Tuple[float, float] = (0.5, 2.0),
        cost_range: Tuple[float, float] = (0.5, 2.0),
        num_points: int = 10
    ) -> pd.DataFrame:
        """Perform sensitivity analysis on EOQ parameters.
        
        Args:
            demand_range: Range of demand multipliers (min, max)
            cost_range: Range of cost multipliers (min, max)
            num_points: Number of points to evaluate
            
        Returns:
            DataFrame with sensitivity analysis results
        """
        results = []
        
        # Demand sensitivity
        demand_multipliers = np.linspace(demand_range[0], demand_range[1], num_points)
        for mult in demand_multipliers:
            temp_model = EOQModel(
                annual_demand=self.annual_demand * mult,
                ordering_cost=self.ordering_cost,
                holding_cost=self.holding_cost,
                lead_time_days=self.lead_time_days,
                safety_stock=self.safety_stock,
                service_level=self.service_level
            )
            result = temp_model.calculate_eoq()
            results.append({
                'parameter': 'demand',
                'multiplier': mult,
                'value': self.annual_demand * mult,
                'eoq': result.optimal_order_quantity,
                'total_cost': result.total_annual_cost,
                'orders_per_year': result.number_of_orders
            })
        
        # Ordering cost sensitivity
        ordering_cost_multipliers = np.linspace(cost_range[0], cost_range[1], num_points)
        for mult in ordering_cost_multipliers:
            temp_model = EOQModel(
                annual_demand=self.annual_demand,
                ordering_cost=self.ordering_cost * mult,
                holding_cost=self.holding_cost,
                lead_time_days=self.lead_time_days,
                safety_stock=self.safety_stock,
                service_level=self.service_level
            )
            result = temp_model.calculate_eoq()
            results.append({
                'parameter': 'ordering_cost',
                'multiplier': mult,
                'value': self.ordering_cost * mult,
                'eoq': result.optimal_order_quantity,
                'total_cost': result.total_annual_cost,
                'orders_per_year': result.number_of_orders
            })
        
        # Holding cost sensitivity
        holding_cost_multipliers = np.linspace(cost_range[0], cost_range[1], num_points)
        for mult in holding_cost_multipliers:
            temp_model = EOQModel(
                annual_demand=self.annual_demand,
                ordering_cost=self.ordering_cost,
                holding_cost=self.holding_cost * mult,
                lead_time_days=self.lead_time_days,
                safety_stock=self.safety_stock,
                service_level=self.service_level
            )
            result = temp_model.calculate_eoq()
            results.append({
                'parameter': 'holding_cost',
                'multiplier': mult,
                'value': self.holding_cost * mult,
                'eoq': result.optimal_order_quantity,
                'total_cost': result.total_annual_cost,
                'orders_per_year': result.number_of_orders
            })
        
        return pd.DataFrame(results)
    
    def simulate_inventory_levels(
        self, 
        days: int = 365,
        initial_stock: Optional[float] = None
    ) -> pd.DataFrame:
        """Simulate inventory levels over time.
        
        Args:
            days: Number of days to simulate
            initial_stock: Initial stock level (defaults to EOQ)
            
        Returns:
            DataFrame with daily inventory levels
        """
        result = self.calculate_eoq()
        
        if initial_stock is None:
            initial_stock = result.optimal_order_quantity
        
        # Generate time series
        time_points = np.linspace(0, days, days * 4)  # 4 points per day
        inventory_levels = []
        
        current_stock = initial_stock
        last_order_day = 0
        
        for t in time_points:
            # Daily demand
            daily_demand = self.annual_demand / 365
            
            # Check if we need to reorder
            if (current_stock <= result.reorder_point and 
                t - last_order_day >= result.cycle_time_days):
                current_stock += result.optimal_order_quantity
                last_order_day = t
            
            # Reduce inventory by demand
            current_stock = max(0, current_stock - daily_demand / 4)  # Divide by 4 for hourly simulation
            
            inventory_levels.append({
                'day': t,
                'inventory_level': current_stock,
                'reorder_point': result.reorder_point,
                'optimal_order_quantity': result.optimal_order_quantity
            })
        
        return pd.DataFrame(inventory_levels)


class EOQAnalyzer:
    """Analyzer for multiple EOQ models and comparison."""
    
    def __init__(self):
        """Initialize the analyzer."""
        self.models: Dict[str, EOQModel] = {}
        self.results: Dict[str, EOQResult] = {}
    
    def add_model(self, name: str, model: EOQModel) -> None:
        """Add an EOQ model for analysis.
        
        Args:
            name: Name identifier for the model
            model: EOQModel instance
        """
        self.models[name] = model
        self.results[name] = model.calculate_eoq()
    
    def compare_models(self) -> pd.DataFrame:
        """Compare multiple EOQ models.
        
        Returns:
            DataFrame with comparison results
        """
        if not self.results:
            raise ValueError("No models added for comparison")
        
        comparison_data = []
        for name, result in self.results.items():
            comparison_data.append({
                'model_name': name,
                'optimal_order_quantity': result.optimal_order_quantity,
                'annual_ordering_cost': result.annual_ordering_cost,
                'annual_holding_cost': result.annual_holding_cost,
                'total_annual_cost': result.total_annual_cost,
                'number_of_orders': result.number_of_orders,
                'cycle_time_days': result.cycle_time_days,
                'reorder_point': result.reorder_point,
                'service_level': result.service_level
            })
        
        return pd.DataFrame(comparison_data)
    
    def find_best_model(self, metric: str = 'total_annual_cost') -> str:
        """Find the best model based on a specific metric.
        
        Args:
            metric: Metric to optimize ('total_annual_cost', 'number_of_orders', etc.)
            
        Returns:
            Name of the best model
        """
        if not self.results:
            raise ValueError("No models added for comparison")
        
        comparison_df = self.compare_models()
        
        if metric == 'total_annual_cost':
            best_model = comparison_df.loc[comparison_df[metric].idxmin(), 'model_name']
        else:
            # For other metrics, assume lower is better
            best_model = comparison_df.loc[comparison_df[metric].idxmin(), 'model_name']
        
        return best_model


def calculate_eoq_from_dataframe(
    df: pd.DataFrame,
    demand_col: str = 'annual_demand',
    ordering_cost_col: str = 'ordering_cost',
    holding_cost_col: str = 'holding_cost',
    lead_time_col: str = 'lead_time_days',
    safety_stock_col: str = 'safety_stock',
    service_level_col: str = 'service_level'
) -> pd.DataFrame:
    """Calculate EOQ for multiple items from a DataFrame.
    
    Args:
        df: DataFrame with inventory item data
        demand_col: Column name for annual demand
        ordering_cost_col: Column name for ordering cost
        holding_cost_col: Column name for holding cost
        lead_time_col: Column name for lead time
        safety_stock_col: Column name for safety stock
        service_level_col: Column name for service level
        
    Returns:
        DataFrame with EOQ results for each item
    """
    results = []
    
    for _, row in df.iterrows():
        try:
            model = EOQModel(
                annual_demand=row[demand_col],
                ordering_cost=row[ordering_cost_col],
                holding_cost=row[holding_cost_col],
                lead_time_days=row.get(lead_time_col, 0),
                safety_stock=row.get(safety_stock_col, 0),
                service_level=row.get(service_level_col, 0.95)
            )
            
            result = model.calculate_eoq()
            results.append({
                'item_id': row.get('item_id', 'unknown'),
                'optimal_order_quantity': result.optimal_order_quantity,
                'annual_ordering_cost': result.annual_ordering_cost,
                'annual_holding_cost': result.annual_holding_cost,
                'total_annual_cost': result.total_annual_cost,
                'number_of_orders': result.number_of_orders,
                'cycle_time_days': result.cycle_time_days,
                'reorder_point': result.reorder_point,
                'service_level': result.service_level
            })
            
        except Exception as e:
            logger.warning(f"Error calculating EOQ for item {row.get('item_id', 'unknown')}: {e}")
            continue
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    # Example usage
    model = EOQModel(
        annual_demand=1200,
        ordering_cost=100,
        holding_cost=2,
        lead_time_days=7,
        safety_stock=50,
        service_level=0.95
    )
    
    result = model.calculate_eoq()
    print(f"Optimal Order Quantity: {result.optimal_order_quantity:.2f}")
    print(f"Total Annual Cost: ${result.total_annual_cost:.2f}")
    print(f"Number of Orders: {result.number_of_orders:.1f}")
    print(f"Reorder Point: {result.reorder_point:.2f}")
