"""
UPI Fraud Detection Analysis Dashboard
Interactive Streamlit application for exploring fraud patterns and analysis results
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import ttest_ind, f_oneway, chi2_contingency, pearsonr
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="UPI Fraud Detection Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .stAlert {
        margin-top: 1rem;
    }
    h1 {
        color: #1f77b4;
    }
    h2 {
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

# ==================== DATA LOADING ====================
@st.cache_data
def load_data():
    """Load all datasets"""
    try:
        transactions_df = pd.read_csv('upi_transaction_history.csv')
        customers_df = pd.read_csv('customer_master.csv')
        merchants_df = pd.read_csv('merchant_info.csv')
        devices_df = pd.read_csv('device_info.csv')
        alerts_df = pd.read_csv('fraud_alert_history.csv')
        feedback_df = pd.read_csv('customer_feedback_surveys.csv')

        return transactions_df, customers_df, merchants_df, devices_df, alerts_df, feedback_df
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None, None, None, None

@st.cache_data
def clean_and_process_data(transactions_df, customers_df, merchants_df, devices_df):
    """Clean and process all data"""
    # Clean transactions
    txn_clean = transactions_df.copy()
    txn_clean['merchant_id'] = txn_clean['merchant_id'].fillna('NO_MERCHANT')
    txn_clean['failure_reason'] = txn_clean['failure_reason'].fillna('none')
    txn_clean['fraud_flag'] = txn_clean['fraud_flag'].astype(str).str.upper() == 'TRUE'
    txn_clean['reversal_flag'] = txn_clean['reversal_flag'].astype(str).str.upper() == 'TRUE'

    # Parse timestamps
    def parse_time_component(time_str):
        try:
            parts = str(time_str).split(':')
            if len(parts) == 2:
                minutes = int(parts[0])
                seconds = float(parts[1])
                return minutes, seconds
            return None, None
        except:
            return None, None

    txn_clean[['time_minutes', 'time_seconds']] = txn_clean['timestamp'].apply(
        lambda x: pd.Series(parse_time_component(x))
    )
    txn_clean['time_category'] = pd.cut(txn_clean['time_minutes'],
                                         bins=[0, 15, 30, 45, 60],
                                         labels=['0-15min', '15-30min', '30-45min', '45-60min'])

    # Clean customers
    cust_clean = customers_df.copy()
    cust_clean['date_joined'] = pd.to_datetime(cust_clean['date_joined'], format='%d-%m-%Y', errors='coerce')
    if cust_clean['risk_score'].isnull().sum() > 0:
        cust_clean['risk_score'].fillna(cust_clean['risk_score'].median(), inplace=True)

    # Clean merchants
    merch_clean = merchants_df.copy()
    merch_clean['onboard_date'] = pd.to_datetime(merch_clean['onboard_date'], format='%d-%m-%Y', errors='coerce')
    if merch_clean['risk_score'].isnull().sum() > 0:
        merch_clean['risk_score'].fillna(merch_clean['risk_score'].median(), inplace=True)

    # Clean devices
    dev_clean = devices_df.copy()

    # Normalization and standardization
    scaler_minmax = MinMaxScaler()
    txn_clean['amount_normalized'] = scaler_minmax.fit_transform(txn_clean[['amount']])
    scaler_standard = StandardScaler()
    txn_clean['amount_standardized'] = scaler_standard.fit_transform(txn_clean[['amount']])

    return txn_clean, cust_clean, merch_clean, dev_clean

@st.cache_data
def create_analysis_dataset(_txn_clean, _cust_clean, _merch_clean, _dev_clean):
    """Create comprehensive analysis dataset with derived metrics"""
    # Merge datasets
    df_analysis = _txn_clean.copy()
    df_analysis = df_analysis.merge(_cust_clean, on='customer_id', how='left', suffixes=('', '_cust'))
    df_analysis = df_analysis.merge(_dev_clean, on='device_id', how='left', suffixes=('', '_dev'))
    df_analysis = df_analysis.merge(_merch_clean, on='merchant_id', how='left', suffixes=('', '_merch'))

    # Derived metrics
    # 1. Transaction Value per Customer
    customer_txn_stats = df_analysis.groupby('customer_id').agg({
        'amount': ['sum', 'count', 'mean']
    }).reset_index()
    customer_txn_stats.columns = ['customer_id', 'total_transaction_amount', 'num_transactions', 'avg_transaction_amount']
    customer_txn_stats['transaction_value_per_customer'] = (
        customer_txn_stats['total_transaction_amount'] / customer_txn_stats['num_transactions']
    )
    df_analysis = df_analysis.merge(
        customer_txn_stats[['customer_id', 'transaction_value_per_customer', 'total_transaction_amount', 'num_transactions']],
        on='customer_id', how='left', suffixes=('', '_derived')
    )

    # 2. Merchant Fraud Ratio
    merchant_fraud_stats = df_analysis[df_analysis['merchant_id'] != 'NO_MERCHANT'].groupby('merchant_id').agg({
        'fraud_flag': ['sum', 'count']
    }).reset_index()
    merchant_fraud_stats.columns = ['merchant_id', 'fraud_transactions', 'total_merchant_transactions']
    merchant_fraud_stats['merchant_fraud_ratio'] = (
        merchant_fraud_stats['fraud_transactions'] / merchant_fraud_stats['total_merchant_transactions']
    )
    if 'merchant_fraud_ratio' in df_analysis.columns:
        df_analysis = df_analysis.drop(columns=['merchant_fraud_ratio'])
    df_analysis = df_analysis.merge(merchant_fraud_stats[['merchant_id', 'merchant_fraud_ratio']],
                                     on='merchant_id', how='left')
    df_analysis['merchant_fraud_ratio'] = df_analysis['merchant_fraud_ratio'].fillna(0)

    # 3. Device Fraud Ratio
    device_fraud_stats = df_analysis.groupby('device_id').agg({
        'fraud_flag': ['sum', 'count']
    }).reset_index()
    device_fraud_stats.columns = ['device_id', 'device_fraud_transactions', 'total_device_transactions']
    device_fraud_stats['device_fraud_ratio'] = (
        device_fraud_stats['device_fraud_transactions'] / device_fraud_stats['total_device_transactions']
    )
    if 'device_fraud_ratio' in df_analysis.columns:
        df_analysis = df_analysis.drop(columns=['device_fraud_ratio'])
    df_analysis = df_analysis.merge(device_fraud_stats[['device_id', 'device_fraud_ratio']],
                                     on='device_id', how='left')

    # 4. Transaction Failure Rate
    customer_failure_stats = df_analysis.groupby('customer_id').agg({
        'status': lambda x: (x == 'failed').sum(),
        'transaction_id': 'count'
    }).reset_index()
    customer_failure_stats.columns = ['customer_id', 'failed_transactions', 'total_customer_transactions']
    customer_failure_stats['transaction_failure_rate'] = (
        customer_failure_stats['failed_transactions'] / customer_failure_stats['total_customer_transactions']
    )
    if 'transaction_failure_rate' in df_analysis.columns:
        df_analysis = df_analysis.drop(columns=['transaction_failure_rate'])
    df_analysis = df_analysis.merge(customer_failure_stats[['customer_id', 'transaction_failure_rate']],
                                     on='customer_id', how='left')

    # Additional features
    amount_75th = df_analysis['amount'].quantile(0.75)
    df_analysis['is_high_value'] = df_analysis['amount'] > amount_75th
    df_analysis['is_high_risk_customer'] = df_analysis['risk_score'] > 0.5
    df_analysis['is_merchant_transaction'] = df_analysis['merchant_id'] != 'NO_MERCHANT'
    df_analysis['is_successful'] = df_analysis['status'] == 'success'

    return df_analysis, merchant_fraud_stats, device_fraud_stats

# ==================== LOAD DATA ====================
with st.spinner("Loading data..."):
    transactions_df, customers_df, merchants_df, devices_df, alerts_df, feedback_df = load_data()

    if transactions_df is not None:
        txn_clean, cust_clean, merch_clean, dev_clean = clean_and_process_data(
            transactions_df, customers_df, merchants_df, devices_df
        )
        df_analysis, merchant_fraud_stats, device_fraud_stats = create_analysis_dataset(
            txn_clean, cust_clean, merch_clean, dev_clean
        )

        # Parse feedback dates
        feedback_clean = feedback_df.copy()
        feedback_clean['date_submitted'] = pd.to_datetime(feedback_clean['date_submitted'], format='%d-%m-%Y', errors='coerce')

# ==================== SIDEBAR ====================
st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["📊 Overview", "🧹 Data Quality", "📈 EDA", "📉 Statistical Analysis", "⏰ Time Trends", "🎯 High-Risk Segments"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎛️ Filters")

# Filters
if df_analysis is not None:
    selected_regions = st.sidebar.multiselect(
        "Region",
        options=df_analysis['region'].unique().tolist(),
        default=df_analysis['region'].unique().tolist()
    )

    selected_devices = st.sidebar.multiselect(
        "Device Type",
        options=df_analysis['device_type'].unique().tolist(),
        default=df_analysis['device_type'].unique().tolist()
    )

    selected_channels = st.sidebar.multiselect(
        "Channel",
        options=df_analysis['channel'].unique().tolist(),
        default=df_analysis['channel'].unique().tolist()
    )

    # Apply filters
    df_filtered = df_analysis[
        (df_analysis['region'].isin(selected_regions)) &
        (df_analysis['device_type'].isin(selected_devices)) &
        (df_analysis['channel'].isin(selected_channels))
    ]
else:
    df_filtered = None

# ==================== PAGE: OVERVIEW ====================
if page == "📊 Overview":
    st.title("🔍 UPI Fraud Detection - Dashboard Overview")
    st.markdown("### Comprehensive Analysis of Transaction Fraud Patterns")

    if df_filtered is not None:
        # Key Metrics
        col1, col2, col3, col4, col5 = st.columns(5)

        total_txn = len(df_filtered)
        fraud_count = df_filtered['fraud_flag'].sum()
        fraud_rate = (fraud_count / total_txn * 100) if total_txn > 0 else 0
        avg_amount = df_filtered['amount'].mean()
        success_rate = (df_filtered['is_successful'].sum() / total_txn * 100) if total_txn > 0 else 0

        with col1:
            st.metric("Total Transactions", f"{total_txn:,}")
        with col2:
            st.metric("Fraud Cases", f"{fraud_count:,}", delta=f"{fraud_rate:.2f}%")
        with col3:
            st.metric("Success Rate", f"{success_rate:.1f}%")
        with col4:
            st.metric("Avg Amount", f"₹{avg_amount:.2f}")
        with col5:
            unique_customers = df_filtered['customer_id'].nunique()
            st.metric("Unique Customers", f"{unique_customers:,}")

        st.markdown("---")

        # Two columns for visualizations
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📊 Fraud Distribution by Category")

            # Fraud by transaction type
            fraud_by_type = df_filtered.groupby('transaction_type')['fraud_flag'].agg(['sum', 'count']).reset_index()
            fraud_by_type['fraud_rate'] = (fraud_by_type['sum'] / fraud_by_type['count'] * 100).round(2)

            fig = px.bar(
                fraud_by_type,
                x='transaction_type',
                y='fraud_rate',
                title='Fraud Rate by Transaction Type',
                labels={'fraud_rate': 'Fraud Rate (%)', 'transaction_type': 'Transaction Type'},
                color='fraud_rate',
                color_continuous_scale='Reds'
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### 🌍 Regional Fraud Analysis")

            # Fraud by region
            fraud_by_region = df_filtered.groupby('region')['fraud_flag'].agg(['sum', 'count']).reset_index()
            fraud_by_region['fraud_rate'] = (fraud_by_region['sum'] / fraud_by_region['count'] * 100).round(2)

            fig = px.pie(
                fraud_by_region,
                values='count',
                names='region',
                title='Transaction Distribution by Region',
                hole=0.4
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Full width visualizations
        st.markdown("#### 💰 Transaction Amount Analysis")

        col1, col2 = st.columns(2)

        with col1:
            # Box plot for fraud vs non-fraud amounts
            fig = go.Figure()
            fig.add_trace(go.Box(
                y=df_filtered[df_filtered['fraud_flag'] == False]['amount'],
                name='Non-Fraud',
                marker_color='lightgreen'
            ))
            fig.add_trace(go.Box(
                y=df_filtered[df_filtered['fraud_flag'] == True]['amount'],
                name='Fraud',
                marker_color='red'
            ))
            fig.update_layout(
                title='Transaction Amount: Fraud vs Non-Fraud',
                yaxis_title='Amount',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Device type analysis
            device_fraud = df_filtered.groupby('device_type')['fraud_flag'].agg(['sum', 'count']).reset_index()
            device_fraud['fraud_rate'] = (device_fraud['sum'] / device_fraud['count'] * 100).round(2)

            fig = px.bar(
                device_fraud,
                x='device_type',
                y=['count', 'sum'],
                title='Transactions and Fraud by Device Type',
                labels={'value': 'Count', 'device_type': 'Device Type'},
                barmode='group',
                color_discrete_map={'count': 'lightblue', 'sum': 'red'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        # Summary Statistics
        st.markdown("#### 📋 Summary Statistics")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Transaction Amount**")
            st.dataframe(df_filtered['amount'].describe().round(2))

        with col2:
            st.markdown("**Customer Risk Score**")
            st.dataframe(df_filtered['risk_score'].describe().round(3))

        with col3:
            st.markdown("**Fraud by Status**")
            status_fraud = pd.crosstab(df_filtered['status'], df_filtered['fraud_flag'])
            st.dataframe(status_fraud)

# ==================== PAGE: DATA QUALITY ====================
elif page == "🧹 Data Quality":
    st.title("🧹 Data Quality & Preprocessing")

    if df_analysis is not None:
        tab1, tab2, tab3 = st.tabs(["📊 Missing Values", "🔄 Transformations", "📈 Derived Metrics"])

        with tab1:
            st.markdown("### Missing Values Analysis")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Original Dataset Missing Values")
                missing_data = {
                    'Dataset': ['Transactions', 'Customers', 'Merchants', 'Devices', 'Alerts', 'Feedback'],
                    'Total Missing': [
                        transactions_df.isnull().sum().sum(),
                        customers_df.isnull().sum().sum(),
                        merchants_df.isnull().sum().sum(),
                        devices_df.isnull().sum().sum(),
                        alerts_df.isnull().sum().sum(),
                        feedback_df.isnull().sum().sum()
                    ]
                }
                missing_df = pd.DataFrame(missing_data)

                fig = px.bar(
                    missing_df,
                    x='Dataset',
                    y='Total Missing',
                    title='Missing Values by Dataset',
                    color='Total Missing',
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### Cleaning Strategy Applied")
                st.info("""
                **Transactions:**
                - `merchant_id`: Filled with 'NO_MERCHANT' (justified: P2P transactions)
                - `failure_reason`: Filled with 'none' (justified: successful transactions)

                **Customers:**
                - `risk_score`: Imputed with median (justified: preserves distribution)

                **Merchants:**
                - `risk_score`: Imputed with median (justified: preserves distribution)
                """)

                st.success("✅ All missing values handled appropriately")

        with tab2:
            st.markdown("### Normalization & Standardization")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Min-Max Normalization")
                st.latex(r"X_{norm} = \frac{X - X_{min}}{X_{max} - X_{min}}")
                st.write(f"**Amount Range:** [{txn_clean['amount'].min():.2f}, {txn_clean['amount'].max():.2f}]")
                st.write(f"**Normalized Range:** [0, 1]")

                # Show distribution
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=txn_clean['amount'], name='Original', opacity=0.7))
                fig.add_trace(go.Histogram(x=txn_clean['amount_normalized'], name='Normalized', opacity=0.7))
                fig.update_layout(title='Amount Distribution: Original vs Normalized', barmode='overlay')
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### Z-Score Standardization")
                st.latex(r"X_{std} = \frac{X - \mu}{\sigma}")
                st.write(f"**Original Mean:** {txn_clean['amount'].mean():.2f}")
                st.write(f"**Original Std:** {txn_clean['amount'].std():.2f}")
                st.write(f"**Standardized Mean:** {txn_clean['amount_standardized'].mean():.6f}")
                st.write(f"**Standardized Std:** {txn_clean['amount_standardized'].std():.6f}")

                # Show distribution
                fig = go.Figure()
                fig.add_trace(go.Histogram(x=txn_clean['amount_standardized'], name='Standardized'))
                fig.update_layout(title='Standardized Amount Distribution')
                st.plotly_chart(fig, use_container_width=True)

        with tab3:
            st.markdown("### Derived Metrics")

            st.info("""
            **Four key derived metrics were calculated:**

            1. **Transaction Value per Customer** = Total Transaction Amount / Number of Transactions
            2. **Merchant Fraud Ratio** = Fraud Transactions / Total Transactions by Merchant
            3. **Device Fraud Ratio** = Fraud Transactions / Total Transactions by Device
            4. **Transaction Failure Rate** = Failed Transactions / Total Transactions
            """)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Merchant Fraud Ratios")
                top_risky_merchants = merchant_fraud_stats.nlargest(10, 'merchant_fraud_ratio')
                fig = px.bar(
                    top_risky_merchants,
                    x='merchant_id',
                    y='merchant_fraud_ratio',
                    title='Top 10 High-Risk Merchants',
                    labels={'merchant_fraud_ratio': 'Fraud Ratio', 'merchant_id': 'Merchant ID'}
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.markdown("#### Device Fraud Ratios")
                top_risky_devices = device_fraud_stats.nlargest(10, 'device_fraud_ratio')
                fig = px.bar(
                    top_risky_devices,
                    x='device_id',
                    y='device_fraud_ratio',
                    title='Top 10 High-Risk Devices',
                    labels={'device_fraud_ratio': 'Fraud Ratio', 'device_id': 'Device ID'},
                    color='device_fraud_ratio',
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, use_container_width=True)

# ==================== PAGE: EDA ====================
elif page == "📈 EDA":
    st.title("📈 Exploratory Data Analysis")

    if df_filtered is not None:
        tab1, tab2, tab3, tab4 = st.tabs(["🔥 Fraud Patterns", "📊 Correlations", "🎯 Risk Analysis", "🗺️ Regional Patterns"])

        with tab1:
            st.markdown("### Fraud Pattern Analysis")

            # Multi-dimensional fraud analysis
            col1, col2 = st.columns(2)

            with col1:
                # Fraud by channel
                fraud_by_channel = df_filtered.groupby('channel')['fraud_flag'].agg(['sum', 'count']).reset_index()
                fraud_by_channel['fraud_rate'] = (fraud_by_channel['sum'] / fraud_by_channel['count'] * 100).round(2)

                fig = px.bar(
                    fraud_by_channel,
                    x='channel',
                    y='fraud_rate',
                    title='Fraud Rate by Channel',
                    labels={'fraud_rate': 'Fraud Rate (%)', 'channel': 'Channel'},
                    color='fraud_rate',
                    color_continuous_scale='RdYlGn_r'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Fraud by device type
                fraud_by_device = df_filtered.groupby('device_type')['fraud_flag'].agg(['sum', 'count']).reset_index()
                fraud_by_device['fraud_rate'] = (fraud_by_device['sum'] / fraud_by_device['count'] * 100).round(2)

                fig = px.bar(
                    fraud_by_device,
                    x='device_type',
                    y='fraud_rate',
                    title='Fraud Rate by Device Type',
                    labels={'fraud_rate': 'Fraud Rate (%)', 'device_type': 'Device'},
                    color='fraud_rate',
                    color_continuous_scale='RdYlGn_r'
                )
                st.plotly_chart(fig, use_container_width=True)

            # Heatmap: Region vs Transaction Type
            st.markdown("#### Regional Fraud Heatmap")
            heatmap_data = pd.crosstab(
                df_filtered['region'],
                df_filtered['transaction_type'],
                values=df_filtered['fraud_flag'],
                aggfunc='mean'
            ) * 100

            fig = px.imshow(
                heatmap_data,
                labels=dict(x="Transaction Type", y="Region", color="Fraud Rate (%)"),
                title="Fraud Rate: Region vs Transaction Type",
                color_continuous_scale='Reds',
                aspect='auto'
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.markdown("### Correlation Analysis")

            # Select numerical columns for correlation
            numerical_cols = [
                'amount', 'risk_score', 'fraud_flag', 'reversal_flag',
                'merchant_fraud_ratio', 'device_fraud_ratio', 'transaction_failure_rate',
                'is_high_value', 'is_high_risk_customer', 'is_successful'
            ]

            corr_matrix = df_filtered[numerical_cols].corr()

            fig = px.imshow(
                corr_matrix,
                labels=dict(color="Correlation"),
                x=numerical_cols,
                y=numerical_cols,
                title="Correlation Heatmap of Key Variables",
                color_continuous_scale='RdBu_r',
                aspect='auto',
                zmin=-1,
                zmax=1
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)

            # Key correlations with fraud
            st.markdown("#### Key Correlations with Fraud Flag")
            fraud_corr = corr_matrix['fraud_flag'].sort_values(ascending=False)
            col1, col2 = st.columns(2)

            with col1:
                st.dataframe(fraud_corr.head(5).round(4))
            with col2:
                st.dataframe(fraud_corr.tail(5).round(4))

        with tab3:
            st.markdown("### Risk Score Analysis")

            col1, col2 = st.columns(2)

            with col1:
                # Risk score distribution by fraud status
                fig = go.Figure()
                fig.add_trace(go.Box(
                    y=df_filtered[df_filtered['fraud_flag'] == False]['risk_score'],
                    name='Non-Fraud',
                    marker_color='lightgreen'
                ))
                fig.add_trace(go.Box(
                    y=df_filtered[df_filtered['fraud_flag'] == True]['risk_score'],
                    name='Fraud',
                    marker_color='red'
                ))
                fig.update_layout(
                    title='Risk Score Distribution by Fraud Status',
                    yaxis_title='Risk Score'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                # Risk score histogram
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=df_filtered[df_filtered['fraud_flag'] == False]['risk_score'],
                    name='Non-Fraud',
                    opacity=0.7,
                    marker_color='lightgreen'
                ))
                fig.add_trace(go.Histogram(
                    x=df_filtered[df_filtered['fraud_flag'] == True]['risk_score'],
                    name='Fraud',
                    opacity=0.7,
                    marker_color='red'
                ))
                fig.update_layout(
                    title='Risk Score Histogram by Fraud Status',
                    barmode='overlay',
                    xaxis_title='Risk Score',
                    yaxis_title='Count'
                )
                st.plotly_chart(fig, use_container_width=True)

            # Risk segmentation analysis
            st.markdown("#### Risk Segmentation Performance")
            high_risk = df_filtered[df_filtered['is_high_risk_customer']]
            low_risk = df_filtered[~df_filtered['is_high_risk_customer']]

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("High-Risk Customers", f"{len(high_risk):,}")
            with col2:
                high_risk_fraud_rate = (high_risk['fraud_flag'].sum() / len(high_risk) * 100) if len(high_risk) > 0 else 0
                st.metric("High-Risk Fraud Rate", f"{high_risk_fraud_rate:.2f}%")
            with col3:
                low_risk_fraud_rate = (low_risk['fraud_flag'].sum() / len(low_risk) * 100) if len(low_risk) > 0 else 0
                st.metric("Low-Risk Fraud Rate", f"{low_risk_fraud_rate:.2f}%")

        with tab4:
            st.markdown("### Regional & Merchant Patterns")

            # Regional summary
            regional_summary = df_filtered.groupby('region').agg({
                'transaction_id': 'count',
                'amount': ['sum', 'mean'],
                'fraud_flag': ['sum', 'mean'],
                'is_successful': 'mean'
            }).round(3)
            regional_summary.columns = ['Total Txn', 'Total Amount', 'Avg Amount', 'Fraud Count', 'Fraud Rate', 'Success Rate']

            st.markdown("#### Regional Performance Summary")
            st.dataframe(regional_summary, use_container_width=True)

            # Merchant type analysis (if available)
            if 'merchant_type' in df_filtered.columns:
                st.markdown("#### Merchant Type Analysis")
                merchant_txn = df_filtered[df_filtered['is_merchant_transaction']]
                merchant_summary = merchant_txn.groupby('merchant_type').agg({
                    'transaction_id': 'count',
                    'amount': ['sum', 'mean'],
                    'fraud_flag': ['sum', 'mean']
                }).round(3)
                merchant_summary.columns = ['Total Txn', 'Total Amount', 'Avg Amount', 'Fraud Count', 'Fraud Rate']

                st.dataframe(merchant_summary.sort_values('Fraud Rate', ascending=False), use_container_width=True)

# ==================== PAGE: STATISTICAL ANALYSIS ====================
elif page == "📉 Statistical Analysis":
    st.title("📉 Statistical Hypothesis Testing")

    if df_filtered is not None:
        tab1, tab2, tab3, tab4 = st.tabs(["📊 T-Tests", "📈 ANOVA", "🔗 Chi-Square", "📉 Correlation"])

        with tab1:
            st.markdown("### T-Tests: Comparing Two Groups")

            # Test 1: Android vs iOS amounts
            st.markdown("#### Test 1: Transaction Amounts - Android vs iOS")

            android_amounts = df_filtered[df_filtered['device_type'] == 'android']['amount']
            ios_amounts = df_filtered[df_filtered['device_type'] == 'ios']['amount']

            if len(android_amounts) > 0 and len(ios_amounts) > 0:
                t_stat, p_value = ttest_ind(android_amounts, ios_amounts, equal_var=False)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Android Mean", f"₹{android_amounts.mean():.2f}")
                    st.write(f"N = {len(android_amounts):,}")
                with col2:
                    st.metric("iOS Mean", f"₹{ios_amounts.mean():.2f}")
                    st.write(f"N = {len(ios_amounts):,}")
                with col3:
                    st.metric("T-statistic", f"{t_stat:.4f}")
                    st.metric("P-value", f"{p_value:.6f}")

                if p_value < 0.05:
                    st.success(f"✅ REJECT null hypothesis (p={p_value:.6f} < 0.05)")
                    st.write("**Conclusion:** Significant difference in transaction amounts between Android and iOS users")
                else:
                    st.info(f"ℹ️ FAIL TO REJECT null hypothesis (p={p_value:.6f} ≥ 0.05)")
                    st.write("**Conclusion:** No significant difference in transaction amounts")

                # Visualization
                fig = go.Figure()
                fig.add_trace(go.Box(y=android_amounts, name='Android', marker_color='lightgreen'))
                fig.add_trace(go.Box(y=ios_amounts, name='iOS', marker_color='lightblue'))
                fig.update_layout(title='Transaction Amount Distribution: Android vs iOS', yaxis_title='Amount')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Insufficient data for this test")

            st.markdown("---")

            # Test 2: North vs South amounts
            st.markdown("#### Test 2: Transaction Amounts - North vs South Region")

            north_amounts = df_filtered[df_filtered['region'] == 'north']['amount']
            south_amounts = df_filtered[df_filtered['region'] == 'south']['amount']

            if len(north_amounts) > 0 and len(south_amounts) > 0:
                t_stat2, p_value2 = ttest_ind(north_amounts, south_amounts, equal_var=False)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("North Mean", f"₹{north_amounts.mean():.2f}")
                    st.write(f"N = {len(north_amounts):,}")
                with col2:
                    st.metric("South Mean", f"₹{south_amounts.mean():.2f}")
                    st.write(f"N = {len(south_amounts):,}")
                with col3:
                    st.metric("T-statistic", f"{t_stat2:.4f}")
                    st.metric("P-value", f"{p_value2:.6f}")

                if p_value2 < 0.05:
                    st.success(f"✅ REJECT null hypothesis (p={p_value2:.6f} < 0.05)")
                else:
                    st.info(f"ℹ️ FAIL TO REJECT null hypothesis (p={p_value2:.6f} ≥ 0.05)")
            else:
                st.warning("Insufficient data for this test")

        with tab2:
            st.markdown("### ANOVA: Comparing Multiple Groups")

            # Test: Fraud rates by region
            st.markdown("#### Test: Fraud Rates Across All Regions")

            regions = df_filtered['region'].unique()
            region_fraud_data = [df_filtered[df_filtered['region'] == r]['fraud_flag'].astype(int) for r in regions]

            if len(regions) >= 2 and all(len(data) > 0 for data in region_fraud_data):
                f_stat, p_value_anova = f_oneway(*region_fraud_data)

                st.write("**Regional Fraud Statistics:**")
                regional_stats = []
                for region in regions:
                    region_data = df_filtered[df_filtered['region'] == region]['fraud_flag']
                    regional_stats.append({
                        'Region': region.capitalize(),
                        'Fraud Rate (%)': f"{region_data.mean()*100:.2f}",
                        'N': len(region_data)
                    })
                st.dataframe(pd.DataFrame(regional_stats), use_container_width=True)

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("F-statistic", f"{f_stat:.4f}")
                with col2:
                    st.metric("P-value", f"{p_value_anova:.6f}")

                if p_value_anova < 0.05:
                    st.success(f"✅ REJECT null hypothesis (p={p_value_anova:.6f} < 0.05)")
                    st.write("**Conclusion:** Significant difference in fraud rates across regions")
                else:
                    st.info(f"ℹ️ FAIL TO REJECT null hypothesis (p={p_value_anova:.6f} ≥ 0.05)")

                # Visualization
                fraud_by_region = df_filtered.groupby('region')['fraud_flag'].mean() * 100
                fig = px.bar(
                    x=fraud_by_region.index,
                    y=fraud_by_region.values,
                    labels={'x': 'Region', 'y': 'Fraud Rate (%)'},
                    title='Fraud Rate by Region'
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Insufficient data for this test")

        with tab3:
            st.markdown("### Chi-Square Tests: Association Between Categorical Variables")

            # Test: Fraud vs Channel
            st.markdown("#### Test: Fraud Flag vs Channel")

            contingency_table = pd.crosstab(df_filtered['fraud_flag'], df_filtered['channel'])
            st.write("**Contingency Table:**")
            st.dataframe(contingency_table, use_container_width=True)

            chi2_stat, p_value_chi, dof, expected = chi2_contingency(contingency_table)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Chi-square Statistic", f"{chi2_stat:.4f}")
            with col2:
                st.metric("Degrees of Freedom", f"{dof}")
            with col3:
                st.metric("P-value", f"{p_value_chi:.6f}")

            if p_value_chi < 0.05:
                st.success(f"✅ REJECT null hypothesis (p={p_value_chi:.6f} < 0.05)")
                st.write("**Conclusion:** Fraud occurrence is significantly associated with channel type")
            else:
                st.info(f"ℹ️ FAIL TO REJECT null hypothesis (p={p_value_chi:.6f} ≥ 0.05)")

            # Visualization
            fraud_by_channel_pct = pd.crosstab(df_filtered['channel'], df_filtered['fraud_flag'], normalize='index') * 100
            fig = px.bar(
                fraud_by_channel_pct,
                barmode='group',
                labels={'value': 'Percentage', 'channel': 'Channel'},
                title='Fraud Distribution by Channel (%)'
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.markdown("### Correlation Analysis")

            st.markdown("#### Correlation: Risk Score vs Fraud/Failure/Amount")

            # Pearson correlation
            corr_risk_fraud, p_val_risk_fraud = pearsonr(df_filtered['risk_score'], df_filtered['fraud_flag'].astype(int))
            corr_risk_fail, p_val_risk_fail = pearsonr(df_filtered['risk_score'], df_filtered['transaction_failure_rate'])
            corr_risk_amount, p_val_risk_amount = pearsonr(df_filtered['risk_score'], df_filtered['amount'])

            # Display results
            correlation_results = pd.DataFrame({
                'Pair': ['Risk Score vs Fraud', 'Risk Score vs Failure Rate', 'Risk Score vs Amount'],
                'Correlation (r)': [corr_risk_fraud, corr_risk_fail, corr_risk_amount],
                'P-value': [p_val_risk_fraud, p_val_risk_fail, p_val_risk_amount],
                'Significant': ['Yes' if p < 0.05 else 'No' for p in [p_val_risk_fraud, p_val_risk_fail, p_val_risk_amount]]
            })

            st.dataframe(correlation_results, use_container_width=True)

            # Scatter plots
            col1, col2, col3 = st.columns(3)

            with col1:
                fig = px.scatter(
                    df_filtered.sample(min(5000, len(df_filtered))),
                    x='risk_score',
                    y='fraud_flag',
                    title=f'Risk Score vs Fraud<br>(r={corr_risk_fraud:.3f}, p={p_val_risk_fraud:.4f})',
                    labels={'risk_score': 'Risk Score', 'fraud_flag': 'Fraud Flag'},
                    opacity=0.5
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.scatter(
                    df_filtered.sample(min(5000, len(df_filtered))),
                    x='risk_score',
                    y='transaction_failure_rate',
                    title=f'Risk Score vs Failure Rate<br>(r={corr_risk_fail:.3f}, p={p_val_risk_fail:.4f})',
                    labels={'risk_score': 'Risk Score', 'transaction_failure_rate': 'Failure Rate'},
                    opacity=0.5
                )
                st.plotly_chart(fig, use_container_width=True)

            with col3:
                fig = px.scatter(
                    df_filtered.sample(min(5000, len(df_filtered))),
                    x='risk_score',
                    y='amount',
                    title=f'Risk Score vs Amount<br>(r={corr_risk_amount:.3f}, p={p_val_risk_amount:.4f})',
                    labels={'risk_score': 'Risk Score', 'amount': 'Amount'},
                    opacity=0.5
                )
                st.plotly_chart(fig, use_container_width=True)

        # Assumptions and Limitations
        with st.expander("📋 Statistical Test Assumptions & Limitations"):
            st.markdown("""
            ### T-Tests
            **Assumptions:**
            - Samples are independent
            - Data follows approximately normal distribution (or large sample size by CLT)
            - Used Welch's t-test (equal_var=False) to not assume equal variances

            **Limitations:**
            - Only compares two groups at a time

            ### ANOVA
            **Assumptions:**
            - Samples are independent
            - Homogeneity of variances across groups
            - Normal distribution of residuals

            **Limitations:**
            - Only tells if differences exist, not which groups differ (requires post-hoc tests)

            ### Chi-Square Tests
            **Assumptions:**
            - Expected frequency in each cell should be ≥ 5
            - Observations are independent

            **Limitations:**
            - Only tests association, not causation
            - Sensitive to sample size (large samples may show significance for trivial effects)

            ### Correlation Analysis
            **Assumptions:**
            - Pearson: Assumes linear relationship and continuous variables
            - Spearman: More robust to outliers, detects monotonic relationships

            **Limitations:**
            - Correlation does not imply causation
            - May miss non-linear relationships

            ### General Limitations
            - All tests assume data quality and accurate recording
            - Multiple testing may increase Type I error rate (consider Bonferroni correction)
            - Time-series nature of data may violate independence assumptions
            - Imbalanced classes (fraud vs non-fraud) may affect some tests
            """)

# ==================== PAGE: TIME TRENDS ====================
elif page == "⏰ Time Trends":
    st.title("⏰ Time-Based Trend Analysis")

    if df_analysis is not None and cust_clean is not None:
        tab1, tab2, tab3 = st.tabs(["📅 Temporal Trends", "🕒 Time Patterns", "👥 Cohort Analysis"])

        with tab1:
            st.markdown("### Customer & Merchant Onboarding Trends")

            col1, col2 = st.columns(2)

            with col1:
                # Customer acquisition
                customer_join_monthly = cust_clean.groupby(cust_clean['date_joined'].dt.to_period('M')).size()

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=customer_join_monthly.index.astype(str),
                    y=customer_join_monthly.values,
                    mode='lines+markers',
                    name='Customers',
                    line=dict(color='blue', width=2)
                ))
                fig.update_layout(
                    title='Customer Acquisition Over Time',
                    xaxis_title='Month',
                    yaxis_title='Number of Customers',
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)

                st.info(f"📊 Total months: {len(customer_join_monthly)} | Peak: {customer_join_monthly.max()} customers")

            with col2:
                # Merchant onboarding
                merchant_onboard_monthly = merch_clean.groupby(merch_clean['onboard_date'].dt.to_period('M')).size()

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=merchant_onboard_monthly.index.astype(str),
                    y=merchant_onboard_monthly.values,
                    mode='lines+markers',
                    name='Merchants',
                    line=dict(color='green', width=2)
                ))
                fig.update_layout(
                    title='Merchant Onboarding Over Time',
                    xaxis_title='Month',
                    yaxis_title='Number of Merchants',
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)

                st.info(f"📊 Total months: {len(merchant_onboard_monthly)} | Peak: {merchant_onboard_monthly.max()} merchants")

            # Feedback trends
            st.markdown("### Customer Feedback Trends")
            feedback_monthly = feedback_clean.groupby(feedback_clean['date_submitted'].dt.to_period('M')).agg({
                'feedback_id': 'count',
                'satisfaction_score': 'mean'
            }).reset_index()
            feedback_monthly.columns = ['month', 'feedback_count', 'avg_satisfaction']
            feedback_monthly['month'] = feedback_monthly['month'].astype(str)

            fig = make_subplots(specs=[[{"secondary_y": True}]])

            fig.add_trace(
                go.Bar(x=feedback_monthly['month'], y=feedback_monthly['feedback_count'], name='Feedback Volume'),
                secondary_y=False,
            )

            fig.add_trace(
                go.Scatter(x=feedback_monthly['month'], y=feedback_monthly['avg_satisfaction'],
                          name='Avg Satisfaction', mode='lines+markers', line=dict(color='red', width=3)),
                secondary_y=True,
            )

            fig.update_xaxes(title_text="Month")
            fig.update_yaxes(title_text="Feedback Count", secondary_y=False)
            fig.update_yaxes(title_text="Average Satisfaction Score", secondary_y=True)
            fig.update_layout(title_text="Customer Feedback Volume and Satisfaction Over Time")

            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.markdown("### Transaction Patterns by Time Period")

            # Time category analysis
            time_cat_analysis = df_analysis.groupby('time_category').agg({
                'transaction_id': 'count',
                'fraud_flag': ['sum', 'mean'],
                'amount': 'mean'
            }).reset_index()
            time_cat_analysis.columns = ['time_category', 'total_txn', 'fraud_count', 'fraud_rate', 'avg_amount']
            time_cat_analysis['fraud_rate'] = (time_cat_analysis['fraud_rate'] * 100).round(2)

            col1, col2 = st.columns(2)

            with col1:
                fig = px.bar(
                    time_cat_analysis,
                    x='time_category',
                    y='total_txn',
                    title='Transaction Volume by Time Period',
                    labels={'total_txn': 'Transaction Count', 'time_category': 'Time Period'},
                    color='total_txn',
                    color_continuous_scale='Blues'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.bar(
                    time_cat_analysis,
                    x='time_category',
                    y='fraud_rate',
                    title='Fraud Rate by Time Period',
                    labels={'fraud_rate': 'Fraud Rate (%)', 'time_category': 'Time Period'},
                    color='fraud_rate',
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### Detailed Time Period Statistics")
            st.dataframe(time_cat_analysis, use_container_width=True)

        with tab3:
            st.markdown("### Cohort Analysis")

            # Cohort analysis by customer join year
            df_with_year = df_analysis.copy()
            df_with_year['join_year'] = df_with_year['date_joined'].dt.year

            cohort_analysis = df_with_year.groupby('join_year').agg({
                'customer_id': 'nunique',
                'fraud_flag': ['sum', 'mean'],
                'risk_score': 'mean',
                'amount': 'mean'
            }).round(4)
            cohort_analysis.columns = ['Unique Customers', 'Fraud Count', 'Fraud Rate', 'Avg Risk Score', 'Avg Amount']
            cohort_analysis['Fraud Rate'] = (cohort_analysis['Fraud Rate'] * 100).round(2)

            st.markdown("#### Customer Performance by Join Year")
            st.dataframe(cohort_analysis, use_container_width=True)

            # Visualization
            col1, col2 = st.columns(2)

            with col1:
                fig = px.line(
                    cohort_analysis.reset_index(),
                    x='join_year',
                    y='Unique Customers',
                    title='Customer Base Growth by Cohort',
                    markers=True
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.line(
                    cohort_analysis.reset_index(),
                    x='join_year',
                    y='Fraud Rate',
                    title='Fraud Rate by Customer Cohort',
                    markers=True,
                    color_discrete_sequence=['red']
                )
                st.plotly_chart(fig, use_container_width=True)

# ==================== PAGE: HIGH-RISK SEGMENTS ====================
elif page == "🎯 High-Risk Segments":
    st.title("🎯 High-Risk Segment Identification")

    if df_filtered is not None:
        tab1, tab2, tab3 = st.tabs(["🏪 High-Risk Merchants", "📱 High-Risk Devices", "👤 High-Risk Customers"])

        with tab1:
            st.markdown("### High-Risk Merchant Analysis")

            # Filter merchants with minimum transactions
            min_txn = st.slider("Minimum transactions for analysis", 5, 50, 10)

            high_fraud_merchants = merchant_fraud_stats[
                merchant_fraud_stats['total_merchant_transactions'] >= min_txn
            ].nlargest(20, 'merchant_fraud_ratio')

            col1, col2 = st.columns([2, 1])

            with col1:
                fig = px.bar(
                    high_fraud_merchants.head(10),
                    x='merchant_id',
                    y='merchant_fraud_ratio',
                    title=f'Top 10 High-Risk Merchants (min {min_txn} transactions)',
                    labels={'merchant_fraud_ratio': 'Fraud Ratio', 'merchant_id': 'Merchant ID'},
                    color='merchant_fraud_ratio',
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.metric("Total High-Risk Merchants", len(high_fraud_merchants))
                st.metric("Avg Fraud Ratio", f"{high_fraud_merchants['merchant_fraud_ratio'].mean():.2%}")
                st.metric("Max Fraud Ratio", f"{high_fraud_merchants['merchant_fraud_ratio'].max():.2%}")

            st.markdown("#### Detailed Merchant Risk Data")
            st.dataframe(high_fraud_merchants.head(20), use_container_width=True)

        with tab2:
            st.markdown("### High-Risk Device Analysis")

            # Filter devices with minimum transactions
            min_device_txn = st.slider("Minimum transactions for device analysis", 3, 20, 5)

            high_fraud_devices = device_fraud_stats[
                device_fraud_stats['total_device_transactions'] >= min_device_txn
            ].nlargest(20, 'device_fraud_ratio')

            col1, col2 = st.columns([2, 1])

            with col1:
                fig = px.bar(
                    high_fraud_devices.head(10),
                    x='device_id',
                    y='device_fraud_ratio',
                    title=f'Top 10 High-Risk Devices (min {min_device_txn} transactions)',
                    labels={'device_fraud_ratio': 'Fraud Ratio', 'device_id': 'Device ID'},
                    color='device_fraud_ratio',
                    color_continuous_scale='Oranges'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.metric("Total High-Risk Devices", len(high_fraud_devices))
                st.metric("Avg Fraud Ratio", f"{high_fraud_devices['device_fraud_ratio'].mean():.2%}")
                st.metric("Max Fraud Ratio", f"{high_fraud_devices['device_fraud_ratio'].max():.2%}")

            st.markdown("#### Detailed Device Risk Data")
            st.dataframe(high_fraud_devices.head(20), use_container_width=True)

        with tab3:
            st.markdown("### High-Risk Customer Analysis")

            # Customer risk analysis
            high_risk_customers = df_filtered.groupby('customer_id').agg({
                'fraud_flag': 'sum',
                'transaction_failure_rate': 'first',
                'risk_score': 'first',
                'transaction_id': 'count',
                'amount': 'sum'
            }).reset_index()
            high_risk_customers.columns = ['customer_id', 'fraud_count', 'failure_rate', 'risk_score', 'total_txn', 'total_amount']

            # Filter high-risk customers
            high_risk_customers = high_risk_customers[
                (high_risk_customers['fraud_count'] > 0) | (high_risk_customers['failure_rate'] > 0.3)
            ].nlargest(20, 'fraud_count')

            col1, col2 = st.columns([2, 1])

            with col1:
                fig = px.scatter(
                    high_risk_customers.head(20),
                    x='risk_score',
                    y='fraud_count',
                    size='total_txn',
                    color='failure_rate',
                    hover_data=['customer_id', 'total_amount'],
                    title='High-Risk Customers: Risk Score vs Fraud Count',
                    labels={'risk_score': 'Risk Score', 'fraud_count': 'Fraud Count'},
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                st.metric("Total High-Risk Customers", len(high_risk_customers))
                st.metric("Avg Fraud Count", f"{high_risk_customers['fraud_count'].mean():.1f}")
                st.metric("Avg Risk Score", f"{high_risk_customers['risk_score'].mean():.3f}")

            st.markdown("#### Detailed Customer Risk Data")
            st.dataframe(
                high_risk_customers.head(20).style.format({
                    'fraud_count': '{:.0f}',
                    'failure_rate': '{:.2%}',
                    'risk_score': '{:.3f}',
                    'total_txn': '{:.0f}',
                    'total_amount': '₹{:.2f}'
                }),
                use_container_width=True
            )

        # Recommendations
        st.markdown("---")
        st.markdown("### 💡 Recommendations for Risk Mitigation")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.info("""
            **Merchant Monitoring**
            - Implement enhanced verification for top 10% high-risk merchants
            - Review merchant onboarding process
            - Set transaction limits for high-risk merchants
            """)

        with col2:
            st.warning("""
            **Device Security**
            - Flag devices with fraud ratio > 10%
            - Monitor for rooted/jailbroken devices
            - Implement device fingerprinting
            """)

        with col3:
            st.error("""
            **Customer Protection**
            - Real-time alerts for high-risk customers
            - Additional authentication for risky transactions
            - Customer education programs
            """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>UPI Fraud Detection Dashboard | Built with Streamlit & Plotly | Data Science Analysis</p>
</div>
""", unsafe_allow_html=True)
