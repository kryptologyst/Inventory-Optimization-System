"""Advanced inventory optimization models including Newsvendor and MILP."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from scipy import stats
import pulp
import logging

logger = logging.getLogger(__name__)


@dataclass
class NewsvendorResult:
    """Results from Newsvendor model calculation."""
    
    optimal_order_quantity: float
    expected_profit: float
    service_level: float
    stockout_probability: float
    overstock_probability: float
    critical_ratio: float


@dataclass
class MILPResult:
    """Results from MILP optimization."""
    
    optimal_solution: Dict[str, float]
    total_cost: float
    service_level: float
    is_optimal: bool
    solve_time: float
    gap: float


class NewsvendorModel:
    """Newsvendor model for single-period inventory optimization."""
    
    def __init__(
        self,
        demand_mean: float,
        demand_std: float,
        unit_cost: float,
        selling_price: float,
        salvage_value: float = 0.0,
        service_level: float = 0.95
    ):
        """Initialize Newsvendor model.
        
        Args:
            demand_mean: Mean demand
            demand_std: Standard deviation of demand
            unit_cost: Cost per unit
            selling_price: Selling price per unit
            salvage_value: Salvage value per unsold unit
            service_level: Desired service level
        """
        self.demand_mean = demand_mean
        self.demand_std = demand_std
        self.unit_cost = unit_cost
        self.selling_price = selling_price
        self.salvage_value = salvage_value
        self.service_level = service_level
        
        # Calculate critical ratio
        self.critical_ratio = (selling_price - unit_cost) / (selling_price - salvage_value)
        
        # Validate inputs
        if demand_mean <= 0:
            raise ValueError("Demand mean must be positive")
        if demand_std < 0:
            raise ValueError("Demand standard deviation must be non-negative")
        if unit_cost >= selling_price:
            raise ValueError("Unit cost must be less than selling price")
        if salvage_value > selling_price:
            raise ValueError("Salvage value cannot exceed selling price")
    
    def calculate_optimal_order(self) -> NewsvendorResult:
        """Calculate optimal order quantity.
        
        Returns:
            NewsvendorResult with optimal solution
        """
        # Calculate optimal order quantity using inverse CDF
        optimal_order = stats.norm.ppf(self.critical_ratio, self.demand_mean, self.demand_std)
        
        # Calculate probabilities
        stockout_prob = 1 - stats.norm.cdf(optimal_order, self.demand_mean, self.demand_std)
        overstock_prob = stats.norm.cdf(optimal_order, self.demand_mean, self.demand_std)
        
        # Calculate expected profit
        expected_profit = self._calculate_expected_profit(optimal_order)
        
        return NewsvendorResult(
            optimal_order_quantity=optimal_order,
            expected_profit=expected_profit,
            service_level=1 - stockout_prob,
            stockout_probability=stockout_prob,
            overstock_probability=overstock_prob,
            critical_ratio=self.critical_ratio
        )
    
    def _calculate_expected_profit(self, order_quantity: float) -> float:
        """Calculate expected profit for given order quantity.
        
        Args:
            order_quantity: Order quantity
            
        Returns:
            Expected profit
        """
        # Expected sales
        expected_sales = self.demand_mean * (1 - stats.norm.cdf(order_quantity, self.demand_mean, self.demand_std)) + \
                        order_quantity * stats.norm.cdf(order_quantity, self.demand_mean, self.demand_std)
        
        # Expected leftover inventory
        expected_leftover = order_quantity - expected_sales
        
        # Expected profit
        expected_profit = (self.selling_price - self.unit_cost) * expected_sales - \
                         (self.unit_cost - self.salvage_value) * expected_leftover
        
        return expected_profit
    
    def sensitivity_analysis(self, order_range: Tuple[float, float], num_points: int = 20) -> pd.DataFrame:
        """Perform sensitivity analysis on order quantity.
        
        Args:
            order_range: Range of order quantities to test
            num_points: Number of points to evaluate
            
        Returns:
            DataFrame with sensitivity analysis results
        """
        order_quantities = np.linspace(order_range[0], order_range[1], num_points)
        results = []
        
        for qty in order_quantities:
            stockout_prob = 1 - stats.norm.cdf(qty, self.demand_mean, self.demand_std)
            overstock_prob = stats.norm.cdf(qty, self.demand_mean, self.demand_std)
            expected_profit = self._calculate_expected_profit(qty)
            
            results.append({
                'order_quantity': qty,
                'expected_profit': expected_profit,
                'service_level': 1 - stockout_prob,
                'stockout_probability': stockout_prob,
                'overstock_probability': overstock_prob
            })
        
        return pd.DataFrame(results)


class MultiItemInventoryOptimizer:
    """Multi-item inventory optimization using Mixed Integer Linear Programming."""
    
    def __init__(
        self,
        items: pd.DataFrame,
        constraints: Dict[str, float],
        time_horizon: int = 30
    ):
        """Initialize multi-item optimizer.
        
        Args:
            items: DataFrame with item data (item_id, demand, costs, etc.)
            constraints: Dictionary of constraints (max_capacity, budget, etc.)
            time_horizon: Planning horizon in days
        """
        self.items = items
        self.constraints = constraints
        self.time_horizon = time_horizon
        self.problem = None
        self.results = None
    
    def create_optimization_model(self) -> pulp.LpProblem:
        """Create the MILP optimization model.
        
        Returns:
            PuLP optimization problem
        """
        # Create the problem
        problem = pulp.LpProblem("MultiItemInventoryOptimization", pulp.LpMinimize)
        
        # Decision variables
        order_vars = {}
        inventory_vars = {}
        
        for _, item in self.items.iterrows():
            item_id = item['item_id']
            
            # Order quantity variables (integer)
            for t in range(self.time_horizon):
                order_vars[(item_id, t)] = pulp.LpVariable(
                    f"order_{item_id}_{t}",
                    lowBound=0,
                    cat='Integer'
                )
            
            # Inventory level variables (continuous)
            for t in range(self.time_horizon + 1):
                inventory_vars[(item_id, t)] = pulp.LpVariable(
                    f"inventory_{item_id}_{t}",
                    lowBound=0,
                    cat='Continuous'
                )
        
        # Objective function: minimize total cost
        total_cost = 0
        
        for _, item in self.items.iterrows():
            item_id = item['item_id']
            unit_cost = item['unit_cost']
            holding_cost_rate = item['holding_cost_rate']
            ordering_cost = item['ordering_cost']
            
            # Ordering costs
            for t in range(self.time_horizon):
                total_cost += ordering_cost * order_vars[(item_id, t)]
            
            # Holding costs
            for t in range(self.time_horizon + 1):
                total_cost += unit_cost * holding_cost_rate * inventory_vars[(item_id, t)]
        
        problem += total_cost
        
        # Constraints
        self._add_inventory_balance_constraints(problem, order_vars, inventory_vars)
        self._add_capacity_constraints(problem, inventory_vars)
        self._add_service_level_constraints(problem, inventory_vars)
        
        self.problem = problem
        return problem
    
    def _add_inventory_balance_constraints(
        self, 
        problem: pulp.LpProblem, 
        order_vars: Dict, 
        inventory_vars: Dict
    ) -> None:
        """Add inventory balance constraints."""
        for _, item in self.items.iterrows():
            item_id = item['item_id']
            initial_inventory = item.get('current_stock', 0)
            daily_demand = item.get('daily_demand', item.get('annual_demand', 0) / 365)
            
            # Initial inventory constraint
            problem += inventory_vars[(item_id, 0)] == initial_inventory
            
            # Inventory balance constraints
            for t in range(self.time_horizon):
                problem += (
                    inventory_vars[(item_id, t + 1)] == 
                    inventory_vars[(item_id, t)] + order_vars[(item_id, t)] - daily_demand
                )
    
    def _add_capacity_constraints(
        self, 
        problem: pulp.LpProblem, 
        inventory_vars: Dict
    ) -> None:
        """Add warehouse capacity constraints."""
        if 'max_capacity' in self.constraints:
            max_capacity = self.constraints['max_capacity']
            
            for t in range(self.time_horizon + 1):
                total_inventory = pulp.lpSum([
                    inventory_vars[(item_id, t)] 
                    for item_id in self.items['item_id']
                ])
                problem += total_inventory <= max_capacity
    
    def _add_service_level_constraints(
        self, 
        problem: pulp.LpProblem, 
        inventory_vars: Dict
    ) -> None:
        """Add service level constraints."""
        if 'min_service_level' in self.constraints:
            min_service_level = self.constraints['min_service_level']
            
            for _, item in self.items.iterrows():
                item_id = item['item_id']
                daily_demand = item.get('daily_demand', item.get('annual_demand', 0) / 365)
                lead_time = item.get('lead_time_days', 1)
                
                # Service level constraint: inventory should cover lead time demand
                for t in range(self.time_horizon):
                    required_inventory = daily_demand * lead_time * min_service_level
                    problem += inventory_vars[(item_id, t)] >= required_inventory
    
    def solve(self, solver: str = 'PULP_CBC_CMD', time_limit: int = 300) -> MILPResult:
        """Solve the optimization problem.
        
        Args:
            solver: Solver to use
            time_limit: Time limit in seconds
            
        Returns:
            MILPResult with solution details
        """
        if self.problem is None:
            self.create_optimization_model()
        
        # Solve the problem
        if solver == 'PULP_CBC_CMD':
            solver_instance = pulp.PULP_CBC_CMD(timeLimit=time_limit)
        else:
            solver_instance = solver
        
        start_time = pulp.clock()
        self.problem.solve(solver_instance)
        solve_time = pulp.clock() - start_time
        
        # Extract results
        optimal_solution = {}
        total_cost = 0
        
        if self.problem.status == pulp.LpStatusOptimal:
            is_optimal = True
            
            # Extract variable values
            for var in self.problem.variables():
                optimal_solution[var.name] = var.varValue
                if 'order_' in var.name:
                    total_cost += var.varValue * 100  # Approximate cost calculation
            
            gap = 0.0
        else:
            is_optimal = False
            gap = self.problem.solverModel.getGap() if hasattr(self.problem.solverModel, 'getGap') else 1.0
        
        # Calculate service level
        service_level = self._calculate_service_level(optimal_solution)
        
        self.results = MILPResult(
            optimal_solution=optimal_solution,
            total_cost=total_cost,
            service_level=service_level,
            is_optimal=is_optimal,
            solve_time=solve_time,
            gap=gap
        )
        
        return self.results
    
    def _calculate_service_level(self, solution: Dict[str, float]) -> float:
        """Calculate achieved service level from solution.
        
        Args:
            solution: Dictionary of variable values
            
        Returns:
            Average service level achieved
        """
        service_levels = []
        
        for _, item in self.items.iterrows():
            item_id = item['item_id']
            daily_demand = item.get('daily_demand', item.get('annual_demand', 0) / 365)
            
            # Calculate service level for each time period
            for t in range(self.time_horizon):
                inventory_key = f"inventory_{item_id}_{t}"
                if inventory_key in solution:
                    inventory_level = solution[inventory_key]
                    service_level = min(1.0, inventory_level / daily_demand)
                    service_levels.append(service_level)
        
        return np.mean(service_levels) if service_levels else 0.0
    
    def get_order_recommendations(self) -> pd.DataFrame:
        """Get order recommendations from the solution.
        
        Returns:
            DataFrame with order recommendations
        """
        if self.results is None:
            raise ValueError("Problem must be solved first")
        
        recommendations = []
        
        for _, item in self.items.iterrows():
            item_id = item['item_id']
            
            for t in range(self.time_horizon):
                order_key = f"order_{item_id}_{t}"
                if order_key in self.results.optimal_solution:
                    order_qty = self.results.optimal_solution[order_key]
                    
                    if order_qty > 0:
                        recommendations.append({
                            'item_id': item_id,
                            'period': t,
                            'order_quantity': order_qty,
                            'unit_cost': item['unit_cost'],
                            'total_cost': order_qty * item['unit_cost']
                        })
        
        return pd.DataFrame(recommendations)


class InventoryOptimizationSuite:
    """Suite of inventory optimization models for comprehensive analysis."""
    
    def __init__(self):
        """Initialize the optimization suite."""
        self.models = {}
        self.results = {}
    
    def add_eoq_model(self, name: str, model) -> None:
        """Add EOQ model to the suite."""
        self.models[f"{name}_eoq"] = model
    
    def add_newsvendor_model(self, name: str, model) -> None:
        """Add Newsvendor model to the suite."""
        self.models[f"{name}_newsvendor"] = model
    
    def add_milp_model(self, name: str, model) -> None:
        """Add MILP model to the suite."""
        self.models[f"{name}_milp"] = model
    
    def run_comprehensive_analysis(self, items: pd.DataFrame) -> pd.DataFrame:
        """Run comprehensive analysis across all models.
        
        Args:
            items: DataFrame with item data
            
        Returns:
            DataFrame with comparison results
        """
        results = []
        
        for _, item in items.iterrows():
            item_id = item['item_id']
            
            # EOQ Analysis
            try:
                eoq_model = EOQModel(
                    annual_demand=item.get('annual_demand', 0),
                    ordering_cost=item.get('ordering_cost', 0),
                    holding_cost=item.get('holding_cost', 0)
                )
                eoq_result = eoq_model.calculate_eoq()
                
                results.append({
                    'item_id': item_id,
                    'model_type': 'EOQ',
                    'optimal_quantity': eoq_result.optimal_order_quantity,
                    'total_cost': eoq_result.total_annual_cost,
                    'service_level': eoq_result.service_level,
                    'orders_per_year': eoq_result.number_of_orders
                })
            except Exception as e:
                logger.warning(f"EOQ analysis failed for {item_id}: {e}")
            
            # Newsvendor Analysis
            try:
                demand_mean = item.get('annual_demand', 0) / 365
                demand_std = demand_mean * 0.3  # Assume 30% CV
                
                newsvendor_model = NewsvendorModel(
                    demand_mean=demand_mean,
                    demand_std=demand_std,
                    unit_cost=item.get('unit_cost', 0),
                    selling_price=item.get('unit_cost', 0) * 1.5,  # Assume 50% markup
                    salvage_value=item.get('unit_cost', 0) * 0.5
                )
                newsvendor_result = newsvendor_model.calculate_optimal_order()
                
                results.append({
                    'item_id': item_id,
                    'model_type': 'Newsvendor',
                    'optimal_quantity': newsvendor_result.optimal_order_quantity,
                    'total_cost': newsvendor_result.expected_profit,
                    'service_level': newsvendor_result.service_level,
                    'orders_per_year': 1  # Single period model
                })
            except Exception as e:
                logger.warning(f"Newsvendor analysis failed for {item_id}: {e}")
        
        return pd.DataFrame(results)


if __name__ == "__main__":
    # Example usage
    print("Testing Newsvendor Model...")
    newsvendor = NewsvendorModel(
        demand_mean=100,
        demand_std=20,
        unit_cost=10,
        selling_price=15,
        salvage_value=5
    )
    
    result = newsvendor.calculate_optimal_order()
    print(f"Optimal Order Quantity: {result.optimal_order_quantity:.2f}")
    print(f"Expected Profit: ${result.expected_profit:.2f}")
    print(f"Service Level: {result.service_level:.2%}")
