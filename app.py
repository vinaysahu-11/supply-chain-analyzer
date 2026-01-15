"""
Supply Chain Bottleneck & Efficiency Analyzer
A Flask-based application for analyzing supply chain data

ROBUST VERSION - Handles messy, incomplete datasets gracefully
"""

import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
import re


UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
STATIC_FOLDER = os.path.join(os.path.dirname(__file__), 'static')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
if not os.path.exists(STATIC_FOLDER):
    os.makedirs(STATIC_FOLDER)



def allowed_file(filename):
    return filename.lower().endswith('.csv')


def normalize_column_name(col):
    """
    Normalize column names to standardized format
    Converts: "Order Date", "order_date", "OrderDate" -> "order_date"
    """
    # Convert to lowercase
    col = str(col).lower()
    # Remove special characters and replace spaces with underscores
    col = re.sub(r'[^\w\s]', '', col)
    col = re.sub(r'\s+', '_', col)
    # Remove multiple underscores
    col = re.sub(r'_+', '_', col)
    return col.strip('_')


def find_column(df, possible_names):
    """
    Find a column by checking multiple possible name variations
    Returns: (column_name, normalized_name) or (None, None)
    """
    normalized_cols = {normalize_column_name(col): col for col in df.columns}
    
    for name in possible_names:
        normalized = normalize_column_name(name)
        if normalized in normalized_cols:
            return normalized_cols[normalized], normalized
    
    return None, None


def standardize_columns(df):
    """
    Standardize DataFrame column names
    Maps various column name formats to standard names
    """
    # Define mappings for common column variations
    column_mappings = {
        'order_date': ['order_date', 'orderdate', 'order', 'date_order', 'placed_date'],
        'shipping_date': ['shipping_date', 'shippingdate', 'shipped_date', 'ship_date', 'dispatch_date'],
        'delivery_date': ['delivery_date', 'deliverydate', 'delivered_date', 'receive_date', 'received_date'],
        'order_quantity': ['order_quantity', 'orderquantity', 'quantity', 'qty', 'amount', 'units'],
        'cost': ['cost', 'price', 'shipping_cost', 'total_cost', 'amount', 'value'],
        'status': ['status', 'delivery_status', 'order_status', 'fulfillment_status']
    }
    
    # Create mapping dict
    rename_map = {}
    for standard_name, variations in column_mappings.items():
        col_name, _ = find_column(df, variations)
        if col_name and col_name != standard_name:
            rename_map[col_name] = standard_name
    
    # Rename columns
    if rename_map:
        df = df.rename(columns=rename_map)
    
    return df


def safe_date_parse(df, column_name):
    """
    Safely parse date column with error handling
    Returns: (parsed_series, success_count, total_count)
    """
    try:
        if column_name not in df.columns:
            return None, 0, 0
        
        # Try to parse dates with coerce (converts errors to NaT)
        parsed = pd.to_datetime(df[column_name], errors='coerce')
        
        # Count successful conversions
        success_count = parsed.notna().sum()
        total_count = len(df)
        
        return parsed, success_count, total_count
    
    except Exception as e:
        print(f"Error parsing {column_name}: {str(e)}")
        return None, 0, len(df)


def analyze_supply_chain(df):
    """
    Perform ROBUST supply chain analysis
    Handles missing columns, bad data, and incomplete datasets gracefully
    
    Returns: (processed_df, analysis_results_dict)
    """
    
    # Initialize results with "Not Available" fallbacks
    analysis_results = {
        'avg_processing_time': 'Not Available',
        'avg_delivery_time': 'Not Available',
        'avg_total_lead_time': 'Not Available',
        'max_lead_time': 'Not Available',
        'min_lead_time': 'Not Available',
        'processing_stage_std': 'Not Available',
        'delivery_stage_std': 'Not Available',
        'bottleneck_stage': 'Not Available',
        'bottleneck_variance': 'Not Available',
        'fulfillment_rate': 'Not Available',
        'total_orders': len(df),
        'avg_cost': None,
        'total_cost': None,
        'cost_delivery_correlation': None,
        'monthly_demand': {},
        'peak_demand_month': 1,
        'peak_demand_quantity': 0
    }
    
    try:
        # Step 1: Standardize column names
        df = standardize_columns(df)
        
        # Step 2: Check which columns are available
        has_order_date = 'order_date' in df.columns
        has_shipping_date = 'shipping_date' in df.columns
        has_delivery_date = 'delivery_date' in df.columns
        has_quantity = 'order_quantity' in df.columns
        has_cost = 'cost' in df.columns
        has_status = 'status' in df.columns
        
        # Step 3: Parse dates safely (only if columns exist)
        if has_order_date:
            df['order_date'], order_success, order_total = safe_date_parse(df, 'order_date')
            if order_success < order_total * 0.5:  # Less than 50% valid
                has_order_date = False
        
        if has_shipping_date:
            df['shipping_date'], ship_success, ship_total = safe_date_parse(df, 'shipping_date')
            if ship_success < ship_total * 0.5:
                has_shipping_date = False
        
        if has_delivery_date:
            df['delivery_date'], del_success, del_total = safe_date_parse(df, 'delivery_date')
            if del_success < del_total * 0.5:
                has_delivery_date = False
        
        # Step 4: Clean data - remove rows with missing critical dates
        if has_order_date and has_delivery_date:
            df = df.dropna(subset=['order_date', 'delivery_date'])
        
        # Step 5: Lead Time Analysis (only if dates are available)
        if has_order_date and has_shipping_date and has_delivery_date and len(df) > 0:
            try:
                # Calculate lead times
                df['processing_time'] = (df['shipping_date'] - df['order_date']).dt.days
                df['delivery_time'] = (df['delivery_date'] - df['shipping_date']).dt.days
                df['total_lead_time'] = (df['delivery_date'] - df['order_date']).dt.days
                
                # Remove negative or unrealistic values
                df = df[
                    (df['processing_time'] >= 0) & 
                    (df['delivery_time'] >= 0) & 
                    (df['total_lead_time'] >= 0)
                ]
                
                if len(df) > 0:
                    analysis_results['avg_processing_time'] = round(df['processing_time'].mean(), 2)
                    analysis_results['avg_delivery_time'] = round(df['delivery_time'].mean(), 2)
                    analysis_results['avg_total_lead_time'] = round(df['total_lead_time'].mean(), 2)
                    analysis_results['max_lead_time'] = int(df['total_lead_time'].max())
                    analysis_results['min_lead_time'] = int(df['total_lead_time'].min())
                    
                    # Bottleneck Detection
                    processing_std = df['processing_time'].std()
                    delivery_std = df['delivery_time'].std()
                    
                    analysis_results['processing_stage_std'] = round(processing_std, 2)
                    analysis_results['delivery_stage_std'] = round(delivery_std, 2)
                    
                    if processing_std > delivery_std:
                        analysis_results['bottleneck_stage'] = 'Processing'
                        analysis_results['bottleneck_variance'] = round(processing_std, 2)
                    else:
                        analysis_results['bottleneck_stage'] = 'Delivery'
                        analysis_results['bottleneck_variance'] = round(delivery_std, 2)
            
            except Exception as e:
                print(f"Lead time analysis failed: {str(e)}")
        
        # Step 6: Fulfillment Rate Analysis
        if has_status and len(df) > 0:
            try:
                # Normalize status column
                df['status'] = df['status'].astype(str).str.lower().str.strip()
                on_time_orders = df['status'].str.contains('on.?time|ontime', case=False, na=False).sum()
                total_orders = len(df)
                
                if total_orders > 0:
                    fulfillment_rate = (on_time_orders / total_orders) * 100
                    analysis_results['fulfillment_rate'] = round(fulfillment_rate, 2)
                    analysis_results['total_orders'] = total_orders
            
            except Exception as e:
                print(f"Fulfillment rate calculation failed: {str(e)}")
        
        # Step 7: Cost Analysis
        if has_cost and len(df) > 0:
            try:
                # Convert cost to numeric, coerce errors
                df['cost'] = pd.to_numeric(df['cost'], errors='coerce')
                df = df.dropna(subset=['cost'])
                
                if len(df) > 0 and df['cost'].sum() > 0:
                    analysis_results['avg_cost'] = round(df['cost'].mean(), 2)
                    analysis_results['total_cost'] = round(df['cost'].sum(), 2)
                    
                    # Correlation (only if delivery time exists)
                    if 'delivery_time' in df.columns:
                        correlation = df['cost'].corr(df['delivery_time'])
                        if not pd.isna(correlation):
                            analysis_results['cost_delivery_correlation'] = round(correlation, 3)
            
            except Exception as e:
                print(f"Cost analysis failed: {str(e)}")
        
        # Step 8: Seasonal Demand Analysis
        if has_order_date and has_quantity and len(df) > 0:
            try:
                # Convert quantity to numeric
                df['order_quantity'] = pd.to_numeric(df['order_quantity'], errors='coerce')
                df = df.dropna(subset=['order_quantity'])
                
                if len(df) > 0:
                    df['order_month'] = df['order_date'].dt.month
                    monthly_demand = df.groupby('order_month')['order_quantity'].sum()
                    
                    if len(monthly_demand) > 0:
                        analysis_results['monthly_demand'] = monthly_demand.to_dict()
                        analysis_results['peak_demand_month'] = int(monthly_demand.idxmax())
                        analysis_results['peak_demand_quantity'] = int(monthly_demand.max())
            
            except Exception as e:
                print(f"Seasonal demand analysis failed: {str(e)}")
        
        # If monthly_demand is empty, create a minimal one to avoid template errors
        if not analysis_results['monthly_demand']:
            analysis_results['monthly_demand'] = {1: 0}
        
        return df, analysis_results
    
    except Exception as e:
        print(f"Critical error in analysis: {str(e)}")
        # Return minimal safe results
        return df, analysis_results


def generate_graphs(df, static_folder, show=False):
    """
    Generate matplotlib visualizations
    Handles missing data gracefully - generates only available graphs
    """
    
    plt.style.use('seaborn-v0_8-darkgrid')
    graph_files = {}
    
    try:
        # 1. Stage-wise Delay Bar Chart (only if processing/delivery times exist)
        if 'processing_time' in df.columns and 'delivery_time' in df.columns:
            try:
                if len(df) > 0 and df['processing_time'].notna().any() and df['delivery_time'].notna().any():
                    fig, ax = plt.subplots(figsize=(10, 6))
                    stages = ['Processing', 'Delivery']
                    delays = [df['processing_time'].mean(), df['delivery_time'].mean()]
                    colors = ['#FF6B6B', '#4ECDC4']
                    bars = ax.bar(stages, delays, color=colors, edgecolor='black', linewidth=1.5)
                    ax.set_ylabel('Average Time (Days)', fontsize=12, fontweight='bold')
                    ax.set_title('Stage-wise Delay Analysis', fontsize=14, fontweight='bold')
                    ax.grid(axis='y', alpha=0.3)
                    for bar in bars:
                        height = bar.get_height()
                        if not pd.isna(height):
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
                    graph_path = os.path.join(static_folder, 'stage_delay_chart.png')
                    plt.tight_layout()
                    plt.savefig(graph_path, dpi=100, bbox_inches='tight')
                    if show:
                        plt.show()
                    plt.close()
                    graph_files['stage_delay_chart'] = 'stage_delay_chart.png'
            except Exception as e:
                print(f"Could not generate stage delay chart: {str(e)}")
                plt.close('all')
        
        # 2. Cost vs Delivery Time Scatter Plot
        if 'cost' in df.columns and 'delivery_time' in df.columns:
            try:
                plot_df = df[['delivery_time', 'cost']].dropna()
                if len(plot_df) > 0:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    scatter = ax.scatter(plot_df['delivery_time'], plot_df['cost'], 
                                       alpha=0.6, s=100, c=plot_df['delivery_time'], 
                                       cmap='viridis', edgecolors='black', linewidth=0.5)
                    ax.set_xlabel('Delivery Time (Days)', fontsize=12, fontweight='bold')
                    ax.set_ylabel('Cost ($)', fontsize=12, fontweight='bold')
                    ax.set_title('Cost vs Delivery Time Analysis', fontsize=14, fontweight='bold')
                    cbar = plt.colorbar(scatter, ax=ax)
                    cbar.set_label('Delivery Time (Days)', fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    graph_path = os.path.join(static_folder, 'cost_delivery_scatter.png')
                    plt.tight_layout()
                    plt.savefig(graph_path, dpi=100, bbox_inches='tight')
                    if show:
                        plt.show()
                    plt.close()
                    graph_files['cost_delivery_scatter'] = 'cost_delivery_scatter.png'
            except Exception as e:
                print(f"Could not generate cost scatter plot: {str(e)}")
                plt.close('all')
        
        # 3. Seasonal Demand Trend Graph
        if 'order_month' in df.columns and 'order_quantity' in df.columns:
            try:
                monthly_demand = df.groupby('order_month')['order_quantity'].sum()
                if len(monthly_demand) > 0:
                    fig, ax = plt.subplots(figsize=(12, 6))
                    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                    month_labels = [month_names[m-1] if 1 <= m <= 12 else f'Month {m}' 
                                   for m in monthly_demand.index]
                    bars = ax.bar(month_labels, monthly_demand.values, 
                                 color='#95E1D3', edgecolor='#38ada9', linewidth=2)
                    ax.set_xlabel('Month', fontsize=12, fontweight='bold')
                    ax.set_ylabel('Order Quantity', fontsize=12, fontweight='bold')
                    ax.set_title('Seasonal Demand Pattern (Monthly)', fontsize=14, fontweight='bold')
                    ax.grid(axis='y', alpha=0.3)
                    for bar in bars:
                        height = bar.get_height()
                        if not pd.isna(height):
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{int(height)}', ha='center', va='bottom', fontweight='bold')
                    plt.xticks(rotation=45)
                    graph_path = os.path.join(static_folder, 'seasonal_demand_trend.png')
                    plt.tight_layout()
                    plt.savefig(graph_path, dpi=100, bbox_inches='tight')
                    if show:
                        plt.show()
                    plt.close()
                    graph_files['seasonal_demand_trend'] = 'seasonal_demand_trend.png'
            except Exception as e:
                print(f"Could not generate seasonal demand chart: {str(e)}")
                plt.close('all')
        
    except Exception as e:
        print(f"Error in graph generation: {str(e)}")
        plt.close('all')
    
    return graph_files

def cli_main():
    parser = argparse.ArgumentParser(description='Supply Chain Bottleneck & Efficiency Analyzer (CLI Version)')
    parser.add_argument('csv_file', type=str, help='Path to the supply chain CSV file')
    parser.add_argument('--show-graphs', action='store_true', help='Display graphs after analysis')
    args = parser.parse_args()

    if not os.path.exists(args.csv_file):
        print(f"Error: File '{args.csv_file}' does not exist.")
        sys.exit(1)
    if not allowed_file(args.csv_file):
        print("Error: Only CSV files are supported.")
        sys.exit(1)

    try:
        try:
            df = pd.read_csv(args.csv_file, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(args.csv_file, encoding='latin-1')
        except Exception as e:
            print(f'Error reading CSV file: {str(e)}. Please check file format.')
            sys.exit(1)

        if df.empty:
            print('The uploaded CSV file is empty. Please upload a file with data.')
            sys.exit(1)

        original_shape = df.shape
        df, analysis_results = analyze_supply_chain(df)
        graph_files = generate_graphs(df, STATIC_FOLDER, show=args.show_graphs)

        print("\n--- SUPPLY CHAIN ANALYSIS RESULTS ---\n")
        for k, v in analysis_results.items():
            print(f"{k.replace('_', ' ').title()}: {v}")
        print(f"\nData shape (rows, columns): {original_shape}")

        if graph_files:
            print("\nGraphs generated:")
            for name, fname in graph_files.items():
                print(f"  {name}: {os.path.join(STATIC_FOLDER, fname)}")
            if args.show_graphs:
                print("\nGraphs displayed. Close the graph window(s) to continue.")
        else:
            print("\nNo graphs generated (insufficient data).")

    except pd.errors.ParserError as e:
        print(f'CSV parsing error: {str(e)}. Please ensure the file is properly formatted.')
        sys.exit(1)
    except Exception as e:
        print(f'Unexpected error: {str(e)}. Please try a different file or contact support.')
        sys.exit(1)


def create_sample_data():
    """Create sample supply chain data and save as CSV"""
    np.random.seed(42)
    dates = pd.date_range(start='2025-01-01', end='2025-12-31', freq='D')
    sample_data = {
        'Order_Date': np.random.choice(dates, 100),
        'Shipping_Date': None,
        'Delivery_Date': None,
        'Order_Quantity': np.random.randint(10, 500, 100),
        'Cost': np.random.uniform(100, 10000, 100),
        'Status': np.random.choice(['On-time', 'Late'], 100, p=[0.75, 0.25])
    }
    df = pd.DataFrame(sample_data)
    df = df.sort_values('Order_Date').reset_index(drop=True)
    df['Shipping_Date'] = df['Order_Date'] + pd.to_timedelta(np.random.randint(1, 7, 100), unit='D')
    df['Delivery_Date'] = df['Shipping_Date'] + pd.to_timedelta(np.random.randint(3, 15, 100), unit='D')
    sample_file_path = os.path.join(UPLOAD_FOLDER, 'sample_supply_chain_data.csv')
    df.to_csv(sample_file_path, index=False)
    print(f'Sample data created at: {sample_file_path}')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--create-sample':
        create_sample_data()
    else:
        cli_main()
