"""Data generation and management for inventory optimization system."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


@dataclass
class InventoryItem:
    """Represents an inventory item with its properties."""
    
    item_id: str
    name: str
    category: str
    unit_cost: float
    holding_cost_rate: float
    ordering_cost: float
    lead_time_days: int
    min_order_quantity: int
    max_order_quantity: int
    shelf_life_days: Optional[int] = None


class InventoryDataGenerator:
    """Generates synthetic inventory data for testing and demonstration."""
    
    def __init__(self, random_seed: int = 42):
        """Initialize the data generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def generate_items(self, num_items: int = 50) -> List[InventoryItem]:
        """Generate synthetic inventory items.
        
        Args:
            num_items: Number of items to generate
            
        Returns:
            List of InventoryItem objects
        """
        categories = [
            "Electronics", "Clothing", "Food", "Books", "Home & Garden",
            "Sports", "Beauty", "Automotive", "Toys", "Health"
        ]
        
        items = []
        for i in range(num_items):
            category = np.random.choice(categories)
            unit_cost = np.random.lognormal(mean=3, sigma=1)  # $20-$200 range
            holding_cost_rate = np.random.uniform(0.15, 0.35)  # 15-35% annually
            ordering_cost = np.random.uniform(50, 500)
            lead_time = np.random.randint(1, 21)  # 1-20 days
            
            items.append(InventoryItem(
                item_id=f"ITEM_{i:03d}",
                name=f"{category} Item {i+1}",
                category=category,
                unit_cost=unit_cost,
                holding_cost_rate=holding_cost_rate,
                ordering_cost=ordering_cost,
                lead_time_days=lead_time,
                min_order_quantity=np.random.randint(10, 100),
                max_order_quantity=np.random.randint(500, 2000),
                shelf_life_days=np.random.randint(30, 365) if category == "Food" else None
            ))
            
        return items
    
    def generate_demand_history(
        self, 
        items: List[InventoryItem], 
        start_date: datetime,
        days: int = 365
    ) -> pd.DataFrame:
        """Generate historical demand data.
        
        Args:
            items: List of inventory items
            start_date: Start date for demand history
            days: Number of days to generate
            
        Returns:
            DataFrame with demand history
        """
        demand_data = []
        
        for item in items:
            # Base demand with seasonality and trends
            base_demand = np.random.poisson(lam=10)  # Average daily demand
            
            # Add seasonality (higher demand in certain months)
            seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * np.arange(days) / 365)
            
            # Add trend (some items growing, others declining)
            trend_factor = 1 + np.random.uniform(-0.1, 0.1) * np.arange(days) / 365
            
            # Add random noise
            noise_factor = np.random.normal(1, 0.2, days)
            
            daily_demand = base_demand * seasonal_factor * trend_factor * noise_factor
            daily_demand = np.maximum(daily_demand, 0)  # Ensure non-negative
            
            for day in range(days):
                current_date = start_date + timedelta(days=day)
                demand_data.append({
                    'date': current_date,
                    'item_id': item.item_id,
                    'demand': int(np.round(daily_demand[day])),
                    'price': item.unit_cost * np.random.uniform(1.2, 2.0),  # Selling price
                    'category': item.category
                })
        
        return pd.DataFrame(demand_data)
    
    def generate_transactions(
        self, 
        items: List[InventoryItem], 
        start_date: datetime,
        days: int = 365
    ) -> pd.DataFrame:
        """Generate transaction data.
        
        Args:
            items: List of inventory items
            start_date: Start date for transactions
            days: Number of days to generate
            
        Returns:
            DataFrame with transaction history
        """
        transactions = []
        
        for item in items:
            # Generate random transaction dates
            num_transactions = np.random.poisson(lam=days * 0.1)  # ~10% of days have transactions
            
            for _ in range(num_transactions):
                transaction_date = start_date + timedelta(
                    days=np.random.randint(0, days)
                )
                
                quantity = np.random.randint(1, 50)
                selling_price = item.unit_cost * np.random.uniform(1.2, 2.0)
                
                transactions.append({
                    'transaction_id': f"TXN_{len(transactions):06d}",
                    'timestamp': transaction_date,
                    'item_id': item.item_id,
                    'customer_id': f"CUST_{np.random.randint(1000, 9999)}",
                    'quantity': quantity,
                    'unit_price': selling_price,
                    'total_amount': quantity * selling_price,
                    'category': item.category
                })
        
        return pd.DataFrame(transactions).sort_values('timestamp')
    
    def generate_current_inventory(self, items: List[InventoryItem]) -> pd.DataFrame:
        """Generate current inventory levels.
        
        Args:
            items: List of inventory items
            
        Returns:
            DataFrame with current inventory levels
        """
        inventory_data = []
        
        for item in items:
            # Current stock level (some items may be out of stock)
            current_stock = np.random.randint(0, item.max_order_quantity // 2)
            
            # Calculate reorder point based on lead time and average demand
            avg_daily_demand = np.random.poisson(lam=10)
            safety_stock = np.random.randint(5, 50)
            reorder_point = avg_daily_demand * item.lead_time_days + safety_stock
            
            inventory_data.append({
                'item_id': item.item_id,
                'current_stock': current_stock,
                'reorder_point': reorder_point,
                'max_capacity': item.max_order_quantity,
                'unit_cost': item.unit_cost,
                'holding_cost_rate': item.holding_cost_rate,
                'ordering_cost': item.ordering_cost,
                'lead_time_days': item.lead_time_days,
                'category': item.category,
                'last_updated': datetime.now()
            })
        
        return pd.DataFrame(inventory_data)
    
    def save_data(self, data: Dict[str, pd.DataFrame], base_path: str = "data/raw") -> None:
        """Save generated data to files.
        
        Args:
            data: Dictionary mapping data type to DataFrame
            base_path: Base path for saving data
        """
        import os
        os.makedirs(base_path, exist_ok=True)
        
        for data_type, df in data.items():
            file_path = os.path.join(base_path, f"{data_type}.csv")
            df.to_csv(file_path, index=False)
            logger.info(f"Saved {data_type} data to {file_path}")


def generate_synthetic_dataset(
    num_items: int = 50,
    days: int = 365,
    random_seed: int = 42,
    save_path: str = "data/raw"
) -> Dict[str, pd.DataFrame]:
    """Generate complete synthetic dataset for inventory optimization.
    
    Args:
        num_items: Number of inventory items to generate
        days: Number of days of historical data
        random_seed: Random seed for reproducibility
        save_path: Path to save the generated data
        
    Returns:
        Dictionary containing all generated datasets
    """
    generator = InventoryDataGenerator(random_seed=random_seed)
    
    # Generate items
    items = generator.generate_items(num_items)
    
    # Generate historical data
    start_date = datetime.now() - timedelta(days=days)
    demand_history = generator.generate_demand_history(items, start_date, days)
    transactions = generator.generate_transactions(items, start_date, days)
    current_inventory = generator.generate_current_inventory(items)
    
    # Create items catalog
    items_catalog = pd.DataFrame([
        {
            'item_id': item.item_id,
            'name': item.name,
            'category': item.category,
            'unit_cost': item.unit_cost,
            'holding_cost_rate': item.holding_cost_rate,
            'ordering_cost': item.ordering_cost,
            'lead_time_days': item.lead_time_days,
            'min_order_quantity': item.min_order_quantity,
            'max_order_quantity': item.max_order_quantity,
            'shelf_life_days': item.shelf_life_days
        }
        for item in items
    ])
    
    data = {
        'items_catalog': items_catalog,
        'demand_history': demand_history,
        'transactions': transactions,
        'current_inventory': current_inventory
    }
    
    # Save data
    generator.save_data(data, save_path)
    
    logger.info(f"Generated synthetic dataset with {num_items} items and {days} days of history")
    
    return data


if __name__ == "__main__":
    # Generate sample dataset
    data = generate_synthetic_dataset()
    print("Generated datasets:")
    for name, df in data.items():
        print(f"- {name}: {df.shape}")
