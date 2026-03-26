"""
Project 809: Inventory Optimization System - Basic EOQ Example

This is a simplified example of the EOQ (Economic Order Quantity) model.
For the full modern implementation with advanced models, see main.py and src/ directory.

DISCLAIMER: This is for educational purposes only. Do not use for automated business decisions.
"""

import numpy as np
import matplotlib.pyplot as plt

def basic_eoq_example():
    """Basic EOQ calculation and visualization."""
    
    # Input values for the EOQ model
    annual_demand = 1200     # units per year
    ordering_cost = 100      # cost to place one order
    holding_cost = 2         # cost to hold one unit for a year
    
    # EOQ formula: sqrt((2 * D * S) / H)
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost)
    
    # Calculate number of orders and total costs
    num_orders = annual_demand / eoq
    total_ordering_cost = num_orders * ordering_cost
    avg_inventory = eoq / 2
    total_holding_cost = avg_inventory * holding_cost
    total_inventory_cost = total_ordering_cost + total_holding_cost
    
    # Display results
    print("=" * 50)
    print("BASIC EOQ CALCULATION")
    print("=" * 50)
    print(f"Economic Order Quantity (EOQ): {eoq:.2f} units")
    print(f"Number of Orders per Year: {num_orders:.1f}")
    print(f"Total Ordering Cost: ${total_ordering_cost:.2f}")
    print(f"Total Holding Cost: ${total_holding_cost:.2f}")
    print(f"Total Inventory Cost: ${total_inventory_cost:.2f}")
    print()
    print("For advanced models and interactive demo, run:")
    print("  python main.py")
    print("  streamlit run src/demo/app.py")
    
    # Visualize inventory level over time
    cycle_days = 365 / num_orders
    time = np.linspace(0, 365, 1000)
    inventory = eoq - (eoq / cycle_days) * (time % cycle_days)
    
    plt.figure(figsize=(10, 4))
    plt.plot(time, inventory, 'b-', linewidth=2)
    plt.title('Inventory Level Over Time (EOQ Model)', fontsize=14, fontweight='bold')
    plt.xlabel('Day of the Year')
    plt.ylabel('Inventory Level (units)')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=eoq, color='r', linestyle='--', alpha=0.7, label=f'EOQ = {eoq:.0f}')
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    basic_eoq_example()

