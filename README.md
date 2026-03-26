# Inventory Optimization System

A comprehensive inventory optimization system featuring advanced models, interactive visualizations, and business analytics for supply chain management.

## ⚠️ Important Disclaimer

**This is a research and educational tool only.** The models and recommendations provided are for demonstration purposes and should not be used for automated business decisions without human review. Always consult with supply chain professionals before implementing any inventory optimization strategies.

## Features

### Core Models
- **EOQ (Economic Order Quantity)**: Classic inventory optimization with sensitivity analysis
- **Newsvendor Model**: Single-period optimization with uncertain demand
- **MILP Optimization**: Multi-item optimization with capacity and service level constraints
- **Advanced Analytics**: Comprehensive evaluation framework with business KPIs

### Key Capabilities
- **Synthetic Data Generation**: Realistic inventory datasets for testing and demonstration
- **Multiple Optimization Models**: From simple EOQ to complex MILP formulations
- **Comprehensive Evaluation**: Business metrics, ML metrics, and model comparison
- **Interactive Dashboard**: Streamlit-based demo with real-time parameter adjustment
- **Model Comparison**: Leaderboard and ablation studies across different approaches
- **Rich Visualizations**: Plotly-based charts and interactive plots

### Business KPIs
- Service Level and Fill Rate
- Inventory Turnover Ratio
- Stockout Rate and Cost Analysis
- Total Cost Optimization
- Constraint Feasibility Analysis

## Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/kryptologyst/Inventory-Optimization-System.git
cd Inventory-Optimization-System
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the basic example**:
```bash
python 0809.py
```

4. **Run the full system**:
```bash
python main.py
```

5. **Launch interactive demo**:
```bash
streamlit run src/demo/app.py
```

### Basic Usage

```python
from src.models.eoq import EOQModel
from src.data.generator import generate_synthetic_dataset

# Generate synthetic data
data = generate_synthetic_dataset(num_items=50, days=365)

# Create EOQ model
eoq_model = EOQModel(
    annual_demand=1200,
    ordering_cost=100,
    holding_cost=2,
    lead_time_days=7,
    service_level=0.95
)

# Calculate optimal order quantity
result = eoq_model.calculate_eoq()
print(f"Optimal Order Quantity: {result.optimal_order_quantity:.2f}")
print(f"Total Annual Cost: ${result.total_annual_cost:.2f}")
```

## Project Structure

```
inventory-optimization-system/
├── src/                          # Source code
│   ├── data/                     # Data generation and management
│   │   └── generator.py         # Synthetic data generation
│   ├── models/                   # Optimization models
│   │   ├── eoq.py               # EOQ model implementation
│   │   └── advanced_optimization.py  # Newsvendor and MILP models
│   ├── eval/                     # Evaluation framework
│   │   └── evaluator.py         # Metrics and model comparison
│   ├── demo/                     # Interactive demo
│   │   └── app.py               # Streamlit application
│   └── utils/                    # Utility functions
├── configs/                       # Configuration files
│   └── config.yaml              # Main configuration
├── data/                         # Data storage
│   ├── raw/                      # Raw data files
│   └── processed/               # Processed data files
├── assets/                       # Generated assets
├── tests/                        # Test files
├── notebooks/                    # Jupyter notebooks
├── scripts/                      # Utility scripts
├── main.py                       # Main execution script
├── 0809.py                       # Basic EOQ example
├── requirements.txt              # Python dependencies
├── pyproject.toml               # Project configuration
└── README.md                     # This file
```

## Models and Algorithms

### 1. EOQ (Economic Order Quantity)
- **Purpose**: Minimize total inventory costs
- **Formula**: `EOQ = √(2DS/H)`
- **Features**: Sensitivity analysis, inventory simulation, cost breakdown

### 2. Newsvendor Model
- **Purpose**: Single-period optimization with uncertain demand
- **Features**: Critical ratio calculation, expected profit optimization, probability analysis

### 3. MILP Optimization
- **Purpose**: Multi-item optimization with constraints
- **Features**: Capacity constraints, service level requirements, multi-period planning

### 4. Advanced Analytics
- **Forecasting**: Demand prediction with multiple models
- **Evaluation**: Comprehensive metrics and model comparison
- **Visualization**: Interactive charts and dashboards

## Configuration

The system uses YAML configuration files for easy parameter adjustment:

```yaml
# configs/config.yaml
models:
  eoq:
    enabled: true
    annual_demand: 1200
    ordering_cost: 100
    holding_cost: 2
  
  newsvendor:
    enabled: true
    service_level: 0.95
    lead_time: 7

optimization:
  solver: "pulp"
  time_limit: 300
  constraints:
    max_warehouse_capacity: 5000
    min_service_level: 0.9
```

## Data Schema

### Items Catalog
- `item_id`: Unique item identifier
- `name`: Item name
- `category`: Product category
- `unit_cost`: Cost per unit
- `holding_cost_rate`: Annual holding cost rate
- `ordering_cost`: Cost per order
- `lead_time_days`: Lead time in days

### Demand History
- `date`: Date of demand
- `item_id`: Item identifier
- `demand`: Demand quantity
- `price`: Selling price
- `category`: Product category

### Transactions
- `transaction_id`: Unique transaction identifier
- `timestamp`: Transaction timestamp
- `item_id`: Item identifier
- `customer_id`: Customer identifier
- `quantity`: Transaction quantity
- `unit_price`: Unit price
- `total_amount`: Total transaction amount

## Evaluation Metrics

### Forecasting Metrics
- **MAPE**: Mean Absolute Percentage Error
- **SMAPE**: Symmetric Mean Absolute Percentage Error
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error

### Business KPIs
- **Service Level**: Percentage of demand satisfied
- **Inventory Turns**: Inventory turnover ratio
- **Stockout Rate**: Percentage of stockout periods
- **Fill Rate**: Percentage of demand filled
- **Total Cost**: Sum of all inventory costs

### Optimization Metrics
- **Objective Value**: Optimized cost/objective
- **Feasibility**: Whether solution is feasible
- **Constraint Violations**: Number of violated constraints
- **Solve Time**: Optimization runtime

## Interactive Demo

The Streamlit demo provides:

1. **Data Overview**: Summary statistics and data exploration
2. **EOQ Analysis**: Interactive EOQ calculations with visualizations
3. **Advanced Models**: Newsvendor and MILP optimization
4. **Model Comparison**: Side-by-side model performance comparison
5. **Optimization Dashboard**: Scenario analysis and what-if exploration

### Demo Features
- Real-time parameter adjustment
- Interactive visualizations
- Model comparison leaderboard
- Scenario analysis tools
- Export capabilities

## Development

### Running Tests
```bash
pytest tests/
```

### Code Formatting
```bash
black src/
ruff check src/
```

### Pre-commit Hooks
```bash
pre-commit install
pre-commit run --all-files
```

## Dependencies

### Core Dependencies
- `numpy>=1.24.0`: Numerical computing
- `pandas>=2.0.0`: Data manipulation
- `scikit-learn>=1.3.0`: Machine learning
- `scipy>=1.10.0`: Scientific computing
- `matplotlib>=3.7.0`: Plotting
- `plotly>=5.15.0`: Interactive visualizations

### Optimization
- `cvxpy>=1.3.0`: Convex optimization
- `pulp>=2.7.0`: Linear programming
- `ortools>=9.6.0`: Operations research

### Demo and Visualization
- `streamlit>=1.25.0`: Interactive web app
- `gradio>=3.40.0`: Alternative UI framework

### Development
- `black>=23.0.0`: Code formatting
- `ruff>=0.0.280`: Linting
- `pytest>=7.4.0`: Testing

## Limitations and Considerations

### Model Limitations
- EOQ assumes constant demand and costs
- Newsvendor model is single-period only
- MILP optimization may not scale to very large problems
- Synthetic data may not reflect real-world complexity

### Business Considerations
- Models require accurate demand forecasting
- Cost parameters must be carefully calibrated
- Service level targets should align with business strategy
- Implementation requires change management

### Technical Considerations
- Solver performance depends on problem size
- Some optimizations may not find feasible solutions
- Results should be validated with domain experts
- Regular model retraining may be necessary

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this system in your research or education, please cite:

```bibtex
@software{inventory_optimization_system,
  title={Inventory Optimization System},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Inventory-Optimization-System}
}
```

## Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Review the documentation
- Check the examples in the notebooks directory

## Acknowledgments

- Built with modern Python data science stack
- Inspired by classical operations research methods
- Designed for educational and research purposes
- Follows best practices for reproducible research
# Inventory-Optimization-System
