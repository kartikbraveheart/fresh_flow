"""
FreshFlow sales data: exploration, validation, cleaning and financial analysis.

Run with:  python freshflow.py [path/to/freshflow_sales.csv]
Requires:  numpy
"""

import csv
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# 1. Load dataset
# ---------------------------------------------------------------------------
# If the script cannot find your CSV automatically, put its full path here, e.g.
# MANUAL_CSV_PATH = r"C:\Users\Asus\Downloads\freshflow_sales.csv"
MANUAL_CSV_PATH = r"C:\Users\Asus\PycharmProjects\WelcomeScreen\freshflow_sales.csv"

script_dir = os.path.dirname(os.path.abspath(__file__))
home_dir = os.path.expanduser("~")

candidates = [
    os.path.join(script_dir, "freshflow_sales.csv"),
    os.path.join(script_dir, "dataset", "freshflow_sales.csv"),
    os.path.join(os.getcwd(), "freshflow_sales.csv"),
    os.path.join(os.getcwd(), "dataset", "freshflow_sales.csv"),
    os.path.join(home_dir, "Downloads", "freshflow_sales.csv"),
    os.path.join(home_dir, "Desktop", "freshflow_sales.csv"),
    os.path.join(home_dir, "Documents", "freshflow_sales.csv"),
]

if len(sys.argv) > 1:
    csv_path = sys.argv[1]
elif MANUAL_CSV_PATH:
    csv_path = MANUAL_CSV_PATH
else:
    csv_path = next((p for p in candidates if os.path.exists(p)), None)

if csv_path is None or not os.path.exists(csv_path):
    print("Could not find freshflow_sales.csv. I looked in:")
    for p in candidates:
        print("  ", p)
    sys.exit("Put the CSV in one of those places, or set MANUAL_CSV_PATH near the top of the script.")

print("Using dataset:", csv_path)

with open(csv_path, "r", newline="") as file:
    reader = csv.reader(file)
    headers = next(reader)
    rows = list(reader)

data = np.array(rows, dtype=float)
print("dataset loaded")

# ---------------------------------------------------------------------------
# 2. Basic exploration
# ---------------------------------------------------------------------------
print("Shape:", data.shape)
print("Rows:", data.shape[0])
print("Columns:", data.shape[1])
print("Dimensions:", data.ndim)
print("Data Type:", data.dtype)
print(data[:5])
print(headers)

print("\n--- Missing values per column ---")
for i, column in enumerate(headers):
    print(column, ":", np.sum(np.isnan(data[:, i])))

print("Total missing values:", np.sum(np.isnan(data)))

print("\n--- Unique values per column ---")
for i, column in enumerate(headers):
    print(column, ":", len(np.unique(data[:, i])))

print("\n--- Summary statistics ---")
for i, column in enumerate(headers):
    print("\nColumn:", column)
    print("Minimum:", np.nanmin(data[:, i]))
    print("Maximum:", np.nanmax(data[:, i]))
    print("Mean:", np.nanmean(data[:, i]))
    print("Median:", np.nanmedian(data[:, i]))
    print("Standard Deviation:", np.nanstd(data[:, i]))

# ---------------------------------------------------------------------------
# 3. Data quality checks (raw data)
# ---------------------------------------------------------------------------
print("\n--- Data quality checks ---")

# Duplicate transaction IDs
unique_ids, counts = np.unique(data[:, 0], return_counts=True)
duplicate_ids = unique_ids[counts > 1]
print("Duplicate Transaction IDs:", duplicate_ids)
print("Number of Duplicate IDs:", len(duplicate_ids))

# Day index (1-30)
day_index = data[:, 1]
print("Invalid day records:", np.sum((day_index < 1) | (day_index > 30)))

# Outlet (1-3)
outlet_ids = data[:, 2]
print("Invalid outlet records:", np.sum((outlet_ids < 1) | (outlet_ids > 3)))

# Quantity (> 0)
print("Invalid quantity records:", np.sum(data[:, 5] <= 0))

# Unit price (> 0 when present)
unit_price = data[:, 6]
print("Invalid unit prices:", np.sum((unit_price <= 0) & (~np.isnan(unit_price))))

# Unit cost (> 0 when present)
unit_cost = data[:, 7]
print("Invalid unit costs:", np.sum((unit_cost <= 0) & (~np.isnan(unit_cost))))

# Discount (0-1)
discount = data[:, 8]
print("Invalid discount records:", np.sum((discount < 0) | (discount > 1)))

# Stock
stock = data[:, 9]
print("Negative stock records:", np.sum(stock < 0))
print("Zero stock records:", np.sum(stock == 0))

# Payment code (1-4)
payment_code = data[:, 10]
print("Invalid payment records:", np.sum((payment_code < 1) | (payment_code > 4)))

# Customer rating (1-5 when present)
rating = data[:, 11]
invalid_rating = ((rating < 1) | (rating > 5)) & (~np.isnan(rating))
print("Invalid customer ratings:", np.sum(invalid_rating))

# Product -> category consistency
product_category_mapping = {
    1: 1,
    2: 1,
    3: 1,
    4: 1,
    5: 2,
    6: 2,
    7: 3,
    8: 4,
}

product_code = data[:, 3]
category_code = data[:, 4]

expected_category = np.array(
    [product_category_mapping[product] for product in product_code]
)
category_mismatch = category_code != expected_category

print("Product-category mismatches:", np.sum(category_mismatch))

mismatched_records = data[category_mismatch]
print(mismatched_records)
print("Transaction IDs:", mismatched_records[:, 0])
print("Product codes:", mismatched_records[:, 3])
print("Actual categories:", mismatched_records[:, 4])
print("Expected categories:", expected_category[category_mismatch])

# ---------------------------------------------------------------------------
# 4. Inspect missing values
# ---------------------------------------------------------------------------
print("\n--- Records with missing values ---")

unit_price_index = headers.index("unit_price")
missing_price_mask = np.isnan(data[:, unit_price_index])
print("Records with missing unit prices:")
print(data[missing_price_mask])

unit_cost_index = headers.index("unit_cost")
missing_cost_mask = np.isnan(data[:, unit_cost_index])
print("Records with missing unit costs:")
print(data[missing_cost_mask])

rating_index = headers.index("customer_rating")
missing_rating_mask = np.isnan(data[:, rating_index])
print("Number of missing ratings:", np.sum(missing_rating_mask))
print(data[missing_rating_mask])

# ---------------------------------------------------------------------------
# 5. Cleaning
# ---------------------------------------------------------------------------
clean_data = data.copy()
print("\nOriginal shape:", data.shape)
print("Clean data shape:", clean_data.shape)

# Fix product-category mismatches
product_code = clean_data[:, 3]
category_code = clean_data[:, 4]
expected_category = np.array(
    [product_category_mapping[product] for product in product_code]
)
category_mismatch = category_code != expected_category
print("Mismatches before correction:", np.sum(category_mismatch))

clean_data[category_mismatch, 4] = expected_category[category_mismatch]
print("Mismatches after correction:", np.sum(clean_data[:, 4] != expected_category))

# Re-check remaining issues on the cleaned copy
invalid_outlet_mask = (clean_data[:, 2] < 1) | (clean_data[:, 2] > 3)
print("Invalid outlet records:")
print(clean_data[invalid_outlet_mask])
print("Invalid outlet records:", np.sum(invalid_outlet_mask))

invalid_quantity_mask = clean_data[:, 5] <= 0
print("Invalid quantity count:", np.sum(invalid_quantity_mask))

unit_price = clean_data[:, 6]
invalid_price_mask = (unit_price <= 0) & (~np.isnan(unit_price))
print("Invalid unit price records:")
print(clean_data[invalid_price_mask])
print("Invalid unit prices:", np.sum(invalid_price_mask))

unit_cost = clean_data[:, 7]
invalid_cost_mask = (unit_cost <= 0) & (~np.isnan(unit_cost))
print("Invalid unit cost records:")
print(clean_data[invalid_cost_mask])
print("Invalid unit costs:", np.sum(invalid_cost_mask))

discount = clean_data[:, 8]
invalid_discount_mask = (discount < 0) | (discount > 1)
print("Invalid discount records:")
print(clean_data[invalid_discount_mask])
print("Invalid discount records:", np.sum(invalid_discount_mask))

rating = clean_data[:, 11]
invalid_rating_mask = ((rating < 1) | (rating > 5)) & (~np.isnan(rating))
print("Invalid rating records:")
print(clean_data[invalid_rating_mask])
print("Invalid customer ratings:", np.sum(invalid_rating_mask))

# ---------------------------------------------------------------------------
# 6. Anomaly detection
# ---------------------------------------------------------------------------
print("\n--- Anomalies ---")

# Unusually high unit prices
unit_price = clean_data[:, 6]
high_price_mask = unit_price > 200
print("Unusually high price records:")
print(clean_data[high_price_mask])
print("Number of records:", np.sum(high_price_mask))

valid_prices = unit_price[~np.isnan(unit_price)]
print("Highest unit price:", np.max(valid_prices))
print("Top 10 unit prices:", np.sort(valid_prices)[-10:][::-1])

# Price range per product
product_codes = clean_data[:, 3]
for product in np.unique(product_codes):
    prices = unit_price[product_codes == product]
    prices = prices[~np.isnan(prices)]
    print(
        "Product:", int(product),
        "| Minimum:", np.min(prices),
        "| Median:", np.median(prices),
        "| Maximum:", np.max(prices),
    )

# Products with suspiciously high prices
suspicious_products = [4, 7]
for product in suspicious_products:
    mask = (clean_data[:, 3] == product) & (clean_data[:, 6] > 100)
    print("\nProduct:", product)
    print(clean_data[mask][:, [0, 3, 6]])

# Flagged high-price transaction IDs
high_price_ids = [101468, 102005, 103950]
high_price_anomaly_mask = np.isin(clean_data[:, 0], high_price_ids)
print("High-price anomalies flagged:", np.sum(high_price_anomaly_mask))

# Discount distribution
discount = clean_data[:, 8]
unique_discounts, discount_counts = np.unique(discount, return_counts=True)
for value, count in zip(unique_discounts, discount_counts):
    print("Discount:", value, "| Count:", count)

# High discounts (> 25%)
high_discount_mask = (discount > 0.25) & (discount <= 1)
print("High discount records:")
print(clean_data[high_discount_mask])
print("Number of high discounts:", np.sum(high_discount_mask))

# ---------------------------------------------------------------------------
# 7. Cleaning summary
# ---------------------------------------------------------------------------
print("\n--- Cleaning summary ---")
cleaning_summary = {
    "Product-category mismatches": 4,
    "Invalid outlet IDs": 2,
    "Invalid quantities": 4,
    "Invalid unit prices": 2,
    "Invalid unit costs": 2,
    "Invalid discounts": 2,
    "Invalid customer ratings": 3,
    "High unit-price anomalies": 3,
    "High discount anomalies": 5,
}

for issue, count in cleaning_summary.items():
    print(issue, ":", count)

# ---------------------------------------------------------------------------
# 8. Build the dataset used for financial analysis
# ---------------------------------------------------------------------------
print("\n--- Financial dataset ---")

valid_financial_mask = (
    (clean_data[:, 5] > 0)
    & (clean_data[:, 6] > 0)
    & (clean_data[:, 7] > 0)
    & (clean_data[:, 8] >= 0)
    & (clean_data[:, 8] <= 1)
)

print("Valid financial transactions:", np.sum(valid_financial_mask))
print("Invalid financial transactions:", np.sum(~valid_financial_mask))
print("Missing unit prices:", np.sum(np.isnan(clean_data[:, 6])))
print("Missing unit costs:", np.sum(np.isnan(clean_data[:, 7])))

financial_data = clean_data[valid_financial_mask].copy()

print("Original records:", len(data))
print("Financial analysis records:", len(financial_data))
print("Financial dataset shape:", financial_data.shape)

# ---------------------------------------------------------------------------
# 9. Financial metrics
# ---------------------------------------------------------------------------
print("\n--- Financial metrics ---")

quantity = financial_data[:, 5]
unit_price = financial_data[:, 6]
unit_cost = financial_data[:, 7]
discount_rate = financial_data[:, 8]

gross_sales = quantity * unit_price
print("Total Gross Sales:", np.sum(gross_sales))

discount_amount = gross_sales * discount_rate
print("Total Discount Amount:", np.sum(discount_amount))

net_revenue = gross_sales - discount_amount
print("Total Net Revenue:", np.sum(net_revenue))

cogs = quantity * unit_cost
print("Total COGS:", np.sum(cogs))

gross_profit = net_revenue - cogs
print("Total Gross Profit:", np.sum(gross_profit))

# Average of per-transaction margins (unweighted)
gross_margin = (gross_profit / net_revenue) * 100
print("Overall Gross Profit Margin:", np.mean(gross_margin), "%")

# Revenue-weighted overall margin
overall_gross_margin = (np.sum(gross_profit) / np.sum(net_revenue)) * 100
print("Overall Gross Profit Margin:", overall_gross_margin, "%")

print("Average Transaction Value:", np.mean(net_revenue))
print("Average Quantity per Transaction:", np.mean(quantity))

total_units_sold = np.sum(quantity)
print("Total Units Sold:", total_units_sold)

average_selling_price = np.sum(net_revenue) / total_units_sold
print("Average Selling Price per Unit:", average_selling_price)

average_cost_per_unit = np.sum(cogs) / total_units_sold
print("Average Cost per Unit:", average_cost_per_unit)

profit_per_unit = average_selling_price - average_cost_per_unit
print("Gross Profit per Unit:", profit_per_unit)

discount_percentage = (np.sum(discount_amount) / np.sum(gross_sales)) * 100
print("Overall Discount Percentage:", discount_percentage, "%")