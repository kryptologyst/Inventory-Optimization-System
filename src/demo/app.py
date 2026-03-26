"""Interactive Streamlit demo for inventory optimization system."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data.generator import generate_synthetic_dataset, InventoryDataGenerator
from models.eoq import EOQModel, EOQAnalyzer
from models.advanced_optimization import NewsvendorModel, MultiItemInventoryOptimizer
from eval.evaluator import InventoryEvaluator, ModelComparison

# Page configuration
st.set_page_config(
    page_title="Inventory Optimization System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">📦 Inventory Optimization System</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
    <h4>⚠️ Important Disclaimer</h4>
    <p><strong>This is a research and educational tool only.</strong> The models and recommendations provided 
    are for demonstration purposes and should not be used for automated business decisions without human review. 
    Always consult with supply chain professionals before implementing any inventory optimization strategies.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Data generation parameters
        st.subheader("Data Parameters")
        num_items = st.slider("Number of Items", 10, 100, 50)
        days_history = st.slider("Days of History", 30, 365, 180)
        random_seed = st.number_input("Random Seed", value=42, min_value=1, max_value=1000)
        
        # Model parameters
        st.subheader("Model Parameters")
        service_level = st.slider("Target Service Level", 0.8, 0.99, 0.95)
        holding_cost_rate = st.slider("Holding Cost Rate (%)", 10, 50, 20) / 100
        ordering_cost = st.number_input("Ordering Cost ($)", value=100, min_value=10, max_value=1000)
        
        # Generate data button
        if st.button("Generate New Dataset", type="primary"):
            with st.spinner("Generating synthetic data..."):
                generate_and_cache_data(num_items, days_history, random_seed)
            st.success("Dataset generated successfully!")
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview", 
        "🔧 EOQ Analysis", 
        "📈 Advanced Models", 
        "📋 Model Comparison", 
        "🎯 Optimization"
    ])
    
    with tab1:
        show_overview()
    
    with tab2:
        show_eoq_analysis()
    
    with tab3:
        show_advanced_models()
    
    with tab4:
        show_model_comparison()
    
    with tab5:
        show_optimization()


@st.cache_data
def generate_and_cache_data(num_items: int, days: int, random_seed: int):
    """Generate and cache synthetic data."""
    return generate_synthetic_dataset(
        num_items=num_items,
        days=days,
        random_seed=random_seed
    )


def show_overview():
    """Show data overview and summary statistics."""
    st.header("📊 Data Overview")
    
    # Load cached data
    data = generate_and_cache_data(50, 180, 42)
    
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Items", len(data['items_catalog']))
    
    with col2:
        total_demand = data['demand_history']['demand'].sum()
        st.metric("Total Demand", f"{total_demand:,}")
    
    with col3:
        total_transactions = len(data['transactions'])
        st.metric("Total Transactions", f"{total_transactions:,}")
    
    with col4:
        avg_inventory_value = (data['current_inventory']['current_stock'] * 
                             data['current_inventory']['unit_cost']).sum()
        st.metric("Total Inventory Value", f"${avg_inventory_value:,.0f}")
    
    # Data preview
    st.subheader("Data Preview")
    
    preview_tab1, preview_tab2, preview_tab3, preview_tab4 = st.tabs([
        "Items Catalog", "Demand History", "Transactions", "Current Inventory"
    ])
    
    with preview_tab1:
        st.dataframe(data['items_catalog'].head(10))
    
    with preview_tab2:
        st.dataframe(data['demand_history'].head(10))
    
    with preview_tab3:
        st.dataframe(data['transactions'].head(10))
    
    with preview_tab4:
        st.dataframe(data['current_inventory'].head(10))
    
    # Visualizations
    st.subheader("Key Visualizations")
    
    # Demand by category
    demand_by_category = data['demand_history'].groupby('category')['demand'].sum().reset_index()
    
    fig1 = px.bar(
        demand_by_category, 
        x='category', 
        y='demand',
        title="Total Demand by Category",
        color='demand',
        color_continuous_scale='Blues'
    )
    fig1.update_layout(height=400)
    st.plotly_chart(fig1, use_container_width=True)
    
    # Inventory levels
    inventory_summary = data['current_inventory'].groupby('category').agg({
        'current_stock': 'sum',
        'reorder_point': 'sum',
        'unit_cost': 'mean'
    }).reset_index()
    
    fig2 = px.scatter(
        inventory_summary,
        x='current_stock',
        y='reorder_point',
        size='unit_cost',
        color='category',
        title="Current Stock vs Reorder Points by Category",
        hover_data=['category', 'current_stock', 'reorder_point', 'unit_cost']
    )
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)


def show_eoq_analysis():
    """Show EOQ analysis and visualization."""
    st.header("🔧 EOQ Analysis")
    
    # Load data
    data = generate_and_cache_data(50, 180, 42)
    
    # EOQ parameters
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("EOQ Parameters")
        annual_demand = st.number_input("Annual Demand", value=1200, min_value=100, max_value=10000)
        ordering_cost = st.number_input("Ordering Cost ($)", value=100, min_value=10, max_value=1000)
        holding_cost = st.number_input("Holding Cost ($/unit/year)", value=2.0, min_value=0.1, max_value=10.0)
    
    with col2:
        st.subheader("Additional Parameters")
        lead_time = st.number_input("Lead Time (days)", value=7, min_value=1, max_value=30)
        safety_stock = st.number_input("Safety Stock", value=50, min_value=0, max_value=500)
        service_level = st.slider("Service Level", 0.8, 0.99, 0.95)
    
    # Calculate EOQ
    if st.button("Calculate EOQ", type="primary"):
        try:
            eoq_model = EOQModel(
                annual_demand=annual_demand,
                ordering_cost=ordering_cost,
                holding_cost=holding_cost,
                lead_time_days=lead_time,
                safety_stock=safety_stock,
                service_level=service_level
            )
            
            result = eoq_model.calculate_eoq()
            
            # Display results
            st.subheader("EOQ Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Optimal Order Quantity", f"{result.optimal_order_quantity:.0f}")
            
            with col2:
                st.metric("Total Annual Cost", f"${result.total_annual_cost:.2f}")
            
            with col3:
                st.metric("Orders per Year", f"{result.number_of_orders:.1f}")
            
            with col4:
                st.metric("Reorder Point", f"{result.reorder_point:.0f}")
            
            # Cost breakdown
            st.subheader("Cost Breakdown")
            
            cost_data = {
                'Cost Type': ['Ordering Cost', 'Holding Cost'],
                'Amount ($)': [result.annual_ordering_cost, result.annual_holding_cost]
            }
            
            fig = px.pie(
                values=cost_data['Amount ($)'],
                names=cost_data['Cost Type'],
                title="Annual Cost Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Inventory simulation
            st.subheader("Inventory Level Simulation")
            
            simulation = eoq_model.simulate_inventory_levels(days=90)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=simulation['day'],
                y=simulation['inventory_level'],
                mode='lines',
                name='Inventory Level',
                line=dict(color='blue')
            ))
            fig.add_trace(go.Scatter(
                x=simulation['day'],
                y=simulation['reorder_point'],
                mode='lines',
                name='Reorder Point',
                line=dict(color='red', dash='dash')
            ))
            
            fig.update_layout(
                title="Inventory Levels Over Time",
                xaxis_title="Day",
                yaxis_title="Inventory Level",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Sensitivity analysis
            st.subheader("Sensitivity Analysis")
            
            sensitivity = eoq_model.sensitivity_analysis()
            
            fig = px.line(
                sensitivity,
                x='multiplier',
                y='total_cost',
                color='parameter',
                title="Cost Sensitivity to Parameter Changes",
                labels={'multiplier': 'Parameter Multiplier', 'total_cost': 'Total Cost ($)'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error calculating EOQ: {str(e)}")


def show_advanced_models():
    """Show advanced optimization models."""
    st.header("📈 Advanced Models")
    
    # Load data
    data = generate_and_cache_data(50, 180, 42)
    
    # Model selection
    model_type = st.selectbox(
        "Select Model Type",
        ["Newsvendor Model", "Multi-Item MILP Optimization"]
    )
    
    if model_type == "Newsvendor Model":
        show_newsvendor_model()
    else:
        show_milp_optimization()


def show_newsvendor_model():
    """Show Newsvendor model analysis."""
    st.subheader("Newsvendor Model")
    
    st.markdown("""
    The Newsvendor model optimizes inventory for single-period decisions with uncertain demand.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        demand_mean = st.number_input("Mean Demand", value=100, min_value=10, max_value=1000)
        demand_std = st.number_input("Demand Std Dev", value=20, min_value=1, max_value=100)
        unit_cost = st.number_input("Unit Cost ($)", value=10, min_value=1, max_value=100)
    
    with col2:
        selling_price = st.number_input("Selling Price ($)", value=15, min_value=1, max_value=200)
        salvage_value = st.number_input("Salvage Value ($)", value=5, min_value=0, max_value=100)
        service_level = st.slider("Service Level", 0.8, 0.99, 0.95)
    
    if st.button("Run Newsvendor Analysis", type="primary"):
        try:
            newsvendor = NewsvendorModel(
                demand_mean=demand_mean,
                demand_std=demand_std,
                unit_cost=unit_cost,
                selling_price=selling_price,
                salvage_value=salvage_value,
                service_level=service_level
            )
            
            result = newsvendor.calculate_optimal_order()
            
            # Display results
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Optimal Order Quantity", f"{result.optimal_order_quantity:.0f}")
            
            with col2:
                st.metric("Expected Profit", f"${result.expected_profit:.2f}")
            
            with col3:
                st.metric("Service Level", f"{result.service_level:.1%}")
            
            with col4:
                st.metric("Critical Ratio", f"{result.critical_ratio:.3f}")
            
            # Sensitivity analysis
            st.subheader("Sensitivity Analysis")
            
            sensitivity = newsvendor.sensitivity_analysis(
                order_range=(demand_mean * 0.5, demand_mean * 1.5),
                num_points=20
            )
            
            fig = px.line(
                sensitivity,
                x='order_quantity',
                y='expected_profit',
                title="Expected Profit vs Order Quantity",
                labels={'order_quantity': 'Order Quantity', 'expected_profit': 'Expected Profit ($)'}
            )
            fig.add_vline(x=result.optimal_order_quantity, line_dash="dash", 
                         annotation_text="Optimal Quantity")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Error running Newsvendor analysis: {str(e)}")


def show_milp_optimization():
    """Show MILP optimization results."""
    st.subheader("Multi-Item MILP Optimization")
    
    st.markdown("""
    Mixed Integer Linear Programming optimization for multi-item inventory management
    with capacity and service level constraints.
    """)
    
    # Load data
    data = generate_and_cache_data(50, 180, 42)
    
    # Select subset of items for optimization
    st.subheader("Item Selection")
    
    all_items = data['current_inventory'].copy()
    all_items['annual_demand'] = all_items['current_stock'] * 12  # Rough estimate
    
    selected_items = st.multiselect(
        "Select Items for Optimization",
        options=all_items['item_id'].tolist(),
        default=all_items['item_id'].head(10).tolist()
    )
    
    if selected_items:
        items_subset = all_items[all_items['item_id'].isin(selected_items)].copy()
        
        # Optimization parameters
        col1, col2 = st.columns(2)
        
        with col1:
            max_capacity = st.number_input("Max Warehouse Capacity", value=5000, min_value=1000, max_value=20000)
            min_service_level = st.slider("Min Service Level", 0.8, 0.99, 0.9)
        
        with col2:
            time_horizon = st.number_input("Planning Horizon (days)", value=30, min_value=7, max_value=90)
            time_limit = st.number_input("Solver Time Limit (seconds)", value=300, min_value=60, max_value=1800)
        
        if st.button("Run MILP Optimization", type="primary"):
            try:
                constraints = {
                    'max_capacity': max_capacity,
                    'min_service_level': min_service_level
                }
                
                optimizer = MultiItemInventoryOptimizer(
                    items=items_subset,
                    constraints=constraints,
                    time_horizon=time_horizon
                )
                
                with st.spinner("Solving optimization problem..."):
                    result = optimizer.solve(time_limit=time_limit)
                
                # Display results
                st.subheader("Optimization Results")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Cost", f"${result.total_cost:.2f}")
                
                with col2:
                    st.metric("Service Level", f"{result.service_level:.1%}")
                
                with col3:
                    st.metric("Feasible", "Yes" if result.is_optimal else "No")
                
                with col4:
                    st.metric("Solve Time", f"{result.solve_time:.2f}s")
                
                # Order recommendations
                if result.is_optimal:
                    st.subheader("Order Recommendations")
                    
                    recommendations = optimizer.get_order_recommendations()
                    
                    if not recommendations.empty:
                        st.dataframe(recommendations)
                        
                        # Visualization
                        fig = px.bar(
                            recommendations.groupby('item_id')['order_quantity'].sum().reset_index(),
                            x='item_id',
                            y='order_quantity',
                            title="Total Order Quantities by Item"
                        )
                        fig.update_layout(height=400)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("No orders recommended for the selected parameters.")
                else:
                    st.warning("Optimization did not find a feasible solution. Try adjusting constraints.")
                
            except Exception as e:
                st.error(f"Error running MILP optimization: {str(e)}")


def show_model_comparison():
    """Show model comparison and leaderboard."""
    st.header("📋 Model Comparison")
    
    st.markdown("""
    Compare different inventory optimization models across multiple metrics.
    """)
    
    # Load data
    data = generate_and_cache_data(50, 180, 42)
    
    # Generate sample results for comparison
    if st.button("Generate Model Comparison", type="primary"):
        comparison = ModelComparison()
        
        # Sample data for comparison
        actual_data = {
            'actual_demand': np.random.poisson(100, 100),
            'demand': np.random.poisson(100, 100)
        }
        
        # Add sample model results
        sample_results = {
            'EOQ': {
                'predicted_demand': np.random.poisson(100, 100),
                'inventory_levels': np.random.uniform(50, 200, 100),
                'order_quantities': np.random.poisson(50, 100),
                'unit_costs': np.random.uniform(10, 50, 100),
                'cost_of_goods_sold': 10000,
                'average_inventory_value': 5000
            },
            'Newsvendor': {
                'predicted_demand': np.random.poisson(100, 100),
                'inventory_levels': np.random.uniform(40, 180, 100),
                'order_quantities': np.random.poisson(60, 100),
                'unit_costs': np.random.uniform(10, 50, 100),
                'cost_of_goods_sold': 9500,
                'average_inventory_value': 4500
            },
            'MILP': {
                'predicted_demand': np.random.poisson(100, 100),
                'inventory_levels': np.random.uniform(60, 220, 100),
                'order_quantities': np.random.poisson(45, 100),
                'unit_costs': np.random.uniform(10, 50, 100),
                'cost_of_goods_sold': 10500,
                'average_inventory_value': 5500
            }
        }
        
        for model_name, results in sample_results.items():
            comparison.add_model_result(model_name, results)
        
        # Generate leaderboard
        leaderboard = comparison.generate_leaderboard(actual_data)
        
        st.subheader("Model Leaderboard")
        st.dataframe(leaderboard)
        
        # Visualization
        metrics_to_plot = ['mape', 'service_level', 'total_cost', 'solve_time']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=metrics_to_plot,
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        for i, metric in enumerate(metrics_to_plot):
            row = i // 2 + 1
            col = i % 2 + 1
            
            fig.add_trace(
                go.Bar(
                    x=leaderboard['model_name'],
                    y=leaderboard[metric],
                    name=metric,
                    showlegend=False
                ),
                row=row, col=col
            )
        
        fig.update_layout(height=600, title_text="Model Performance Comparison")
        st.plotly_chart(fig, use_container_width=True)


def show_optimization():
    """Show interactive optimization dashboard."""
    st.header("🎯 Interactive Optimization")
    
    st.markdown("""
    Interactive dashboard for exploring different optimization scenarios and parameters.
    """)
    
    # Load data
    data = generate_and_cache_data(50, 180, 42)
    
    # Scenario analysis
    st.subheader("Scenario Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        scenario_type = st.selectbox(
            "Scenario Type",
            ["Demand Increase", "Cost Reduction", "Service Level Change", "Capacity Constraint"]
        )
    
    with col2:
        scenario_factor = st.slider("Scenario Factor", 0.5, 2.0, 1.0, 0.1)
    
    # Generate scenario results
    if st.button("Run Scenario Analysis", type="primary"):
        st.subheader(f"Scenario: {scenario_type} (Factor: {scenario_factor})")
        
        # Sample scenario results
        scenarios = {
            'Base': {'cost': 10000, 'service_level': 0.95, 'inventory_turns': 6.5},
            'Scenario': {
                'cost': 10000 * scenario_factor if 'Cost' in scenario_type else 10000,
                'service_level': min(0.99, 0.95 * scenario_factor) if 'Service' in scenario_type else 0.95,
                'inventory_turns': 6.5 * scenario_factor if 'Demand' in scenario_type else 6.5
            }
        }
        
        # Display comparison
        comparison_data = []
        for scenario_name, metrics in scenarios.items():
            comparison_data.append({
                'Scenario': scenario_name,
                'Total Cost ($)': metrics['cost'],
                'Service Level (%)': metrics['service_level'] * 100,
                'Inventory Turns': metrics['inventory_turns']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df)
        
        # Visualization
        fig = px.bar(
            comparison_df.melt(id_vars=['Scenario'], var_name='Metric', value_name='Value'),
            x='Metric',
            y='Value',
            color='Scenario',
            barmode='group',
            title="Scenario Comparison"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # What-if analysis
    st.subheader("What-If Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        demand_change = st.slider("Demand Change (%)", -50, 100, 0)
    
    with col2:
        cost_change = st.slider("Cost Change (%)", -30, 50, 0)
    
    with col3:
        service_change = st.slider("Service Level Change (%)", -10, 10, 0)
    
    if st.button("Run What-If Analysis", type="primary"):
        # Calculate impact
        base_cost = 10000
        base_service = 0.95
        base_turns = 6.5
        
        new_cost = base_cost * (1 + cost_change / 100)
        new_service = max(0.5, min(0.99, base_service + service_change / 100))
        new_turns = base_turns * (1 + demand_change / 100)
        
        # Display impact
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Cost Impact", f"${new_cost - base_cost:,.0f}", 
                     delta=f"{cost_change:+.1f}%")
        
        with col2:
            st.metric("Service Level Impact", f"{new_service - base_service:+.3f}", 
                     delta=f"{service_change:+.1f}%")
        
        with col3:
            st.metric("Inventory Turns Impact", f"{new_turns - base_turns:+.2f}", 
                     delta=f"{demand_change:+.1f}%")


if __name__ == "__main__":
    main()
