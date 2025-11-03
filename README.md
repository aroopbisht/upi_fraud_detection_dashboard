# 🔍 UPI Fraud Detection Dashboard

An interactive Streamlit dashboard for comprehensive fraud detection analysis on UPI transaction data.

## 📋 Features

### 6 Interactive Pages:

1. **📊 Overview** - Key metrics, fraud distribution, and high-level insights
2. **🧹 Data Quality** - Missing value analysis, transformations, and derived metrics
3. **📈 EDA** - Exploratory data analysis with interactive visualizations
4. **📉 Statistical Analysis** - Hypothesis testing (T-tests, ANOVA, Chi-Square, Correlation)
5. **⏰ Time Trends** - Temporal analysis and cohort performance
6. **🎯 High-Risk Segments** - Identification of risky merchants, devices, and customers

### Key Capabilities:
- ✅ **Real-time filtering** by region, device type, and channel
- ✅ **Interactive visualizations** using Plotly
- ✅ **Statistical hypothesis testing** with interpretations
- ✅ **Derived metrics** (Fraud ratios, failure rates, transaction values)
- ✅ **Cohort analysis** for customer segmentation
- ✅ **Risk segment identification** with actionable recommendations

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Install Required Packages

```bash
pip install streamlit pandas numpy plotly seaborn matplotlib scipy scikit-learn
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

### Step 2: Verify Data Files

Ensure the following CSV files are in the same directory as `fraud_dashboard.py`:
- `upi_transaction_history.csv`
- `customer_master.csv`
- `merchant_info.csv`
- `device_info.csv`
- `fraud_alert_history.csv`
- `customer_feedback_surveys.csv`

## 📂 Project Structure

```
Capstone Project/
│
├── fraud_dashboard.py              # Main dashboard application
├── fraud_detection_analysis.ipynb  # Jupyter notebook with detailed analysis
├── README_DASHBOARD.md             # This file
│
├── upi_transaction_history.csv     # Transaction data
├── customer_master.csv             # Customer demographics
├── merchant_info.csv               # Merchant information
├── device_info.csv                 # Device details
├── fraud_alert_history.csv         # Fraud alerts
└── customer_feedback_surveys.csv   # Customer feedback
```

## 💻 Usage

### Running the Dashboard

Navigate to the project directory and run:

```bash
streamlit run fraud_dashboard.py
```

The dashboard will automatically open in your default web browser at `http://localhost:8501`

### Alternative: Specify Port

```bash
streamlit run fraud_dashboard.py --server.port 8502
```

### Run in the Background

```bash
streamlit run fraud_dashboard.py &
```

## 🎯 Dashboard Navigation

### Sidebar Controls

**Filters:**
- **Region Filter**: Select one or more regions (North, South, East, West, Central)
- **Device Type Filter**: Filter by Android, iOS, Tablet, Feature Phone
- **Channel Filter**: Filter by App, QR Code, Intent

**Navigation:**
- Use the radio buttons to switch between different analysis pages

### Page Descriptions

#### 📊 Overview Page
- **Key Metrics**: Total transactions, fraud count, success rate, average amount
- **Fraud Distribution**: By transaction type, region, device, channel
- **Amount Analysis**: Box plots and histograms comparing fraud vs non-fraud
- **Summary Statistics**: Descriptive stats for key variables

#### 🧹 Data Quality Page
Three tabs:
- **Missing Values**: Visual analysis of data completeness
- **Transformations**: Min-Max normalization and Z-score standardization
- **Derived Metrics**: Fraud ratios and failure rates visualization

#### 📈 EDA Page
Four tabs:
- **Fraud Patterns**: Multi-dimensional fraud analysis with heatmaps
- **Correlations**: Interactive correlation matrix
- **Risk Analysis**: Risk score distributions and segmentation
- **Regional Patterns**: Regional and merchant type analysis

#### 📉 Statistical Analysis Page
Four tabs with hypothesis testing:
- **T-Tests**: Compare two groups (Android vs iOS, North vs South)
- **ANOVA**: Compare multiple groups (regional fraud rates)
- **Chi-Square**: Test associations (fraud vs channel, status vs device)
- **Correlation**: Risk score relationships with fraud/failure/amount

Each test includes:
- Null and alternative hypotheses
- Test statistics and p-values
- Visual interpretations
- Conclusions

#### ⏰ Time Trends Page
Three tabs:
- **Temporal Trends**: Customer acquisition and merchant onboarding over time
- **Time Patterns**: Transaction volume and fraud by time period
- **Cohort Analysis**: Customer performance by join year

#### 🎯 High-Risk Segments Page
Three tabs:
- **High-Risk Merchants**: Top risky merchants with customizable minimum transactions
- **High-Risk Devices**: Devices with highest fraud ratios
- **High-Risk Customers**: Customers with fraud or high failure rates
- **Recommendations**: Actionable risk mitigation strategies

## 📊 Key Visualizations

The dashboard includes 30+ interactive visualizations:
- Bar charts for categorical comparisons
- Line charts for time series trends
- Scatter plots for correlation analysis
- Box plots for distribution comparisons
- Heatmaps for multi-dimensional patterns
- Pie charts for composition analysis

## 🔧 Customization

### Modify Filters
Edit the sidebar section in `fraud_dashboard.py`:
```python
# Add custom filters
selected_status = st.sidebar.multiselect(
    "Transaction Status",
    options=['success', 'failed'],
    default=['success', 'failed']
)
```

### Add New Pages
1. Create a new page option in the sidebar
2. Add a new conditional block for your page
3. Implement your visualizations and analysis

### Customize Visualizations
All Plotly charts can be customized:
```python
fig.update_layout(
    title="Your Custom Title",
    template="plotly_dark",  # Dark theme
    height=600
)
```

## 📈 Performance Optimization

The dashboard uses Streamlit's caching to improve performance:
- `@st.cache_data` for data loading and processing
- Efficient filtering with pandas
- Sample data for large scatter plots (max 5000 points)

## 🐛 Troubleshooting

### Dashboard won't start
```bash
# Check if streamlit is installed
pip show streamlit

# Reinstall if necessary
pip install --upgrade streamlit
```

### Data loading errors
- Verify all CSV files are in the correct directory
- Check file names match exactly (case-sensitive)
- Ensure CSV files are not corrupted

### Slow performance
- Reduce data size by using date filters
- Clear Streamlit cache: `streamlit cache clear`
- Close other browser tabs

### Port already in use
```bash
# Use a different port
streamlit run fraud_dashboard.py --server.port 8503
```

## 📚 Technical Details

### Data Processing Pipeline
1. **Load Data**: Read all CSV files
2. **Clean Data**: Handle missing values, convert data types
3. **Transform Data**: Normalize and standardize numerical fields
4. **Merge Data**: Combine datasets on key fields
5. **Create Derived Metrics**: Calculate fraud ratios and failure rates
6. **Apply Filters**: Filter based on user selections
7. **Generate Visualizations**: Create interactive charts

### Statistical Tests Implemented
- **Welch's T-Test**: Compare means of two groups (unequal variances)
- **One-Way ANOVA**: Compare means across multiple groups
- **Chi-Square Test**: Test independence of categorical variables
- **Pearson Correlation**: Measure linear relationships
- **Spearman Correlation**: Measure monotonic relationships

### Derived Metrics Formulas
- **Transaction Value per Customer** = Total Amount / Number of Transactions
- **Merchant Fraud Ratio** = Fraud Transactions / Total Merchant Transactions
- **Device Fraud Ratio** = Fraud Transactions / Total Device Transactions
- **Transaction Failure Rate** = Failed Transactions / Total Transactions

## 🎓 Educational Value

This dashboard demonstrates:
- ✅ Interactive data visualization with Streamlit
- ✅ Statistical hypothesis testing
- ✅ Exploratory data analysis best practices
- ✅ Data cleaning and preprocessing
- ✅ Derived feature engineering
- ✅ Real-time filtering and interactivity
- ✅ Professional dashboard design

## 📝 License

This project is for educational purposes as part of a capstone project.

## 👥 Support

For questions or issues:
1. Check the troubleshooting section
2. Review Streamlit documentation: https://docs.streamlit.io
3. Check data file formats and content

## 🚀 Future Enhancements

Potential improvements:
- Machine learning model integration
- Real-time fraud detection
- Export functionality for reports
- Email alerts for high-risk transactions
- User authentication and role-based access
- Database integration for live data

---

**Built with:** Streamlit, Plotly, Pandas, NumPy, SciPy, Scikit-learn

**Dashboard Version:** 1.0.0

**Last Updated:** 2025
