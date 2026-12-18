import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
from groq import Groq

# ============================================================
# 📊 AI BUSINESS ANALYTICS ASSISTANT
# 👩‍💻 Developed by: Tehmina Anwar
# ============================================================

st.set_page_config(
    page_title="AI Business Analytics Assistant",
    page_icon="📊",
    layout="wide"
)

# ---------------- HEADER ----------------

st.title("📊 AI Business Analytics Assistant")
st.markdown("### 👩‍💻 Developed by Tehmina Anwar")

st.write(
    "Upload your business data and get automated analytics, "
    "visualizations, trend analysis, sales prediction and "
    "business insights."
)

st.divider()

# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙️ Dashboard")

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

# ---------------- LOAD DATA ----------------

def load_data(file):
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)


if uploaded_file is None:

    st.info("📌 No file uploaded. Using sample_data.csv")

    try:
        df = pd.read_csv("sample_data.csv")

    except FileNotFoundError:
        st.error(
            "❌ sample_data.csv not found. "
            "Please upload a CSV or Excel file."
        )
        st.stop()

else:

    try:
        df = load_data(uploaded_file)

    except Exception as e:
        st.error(f"❌ File could not be read: {e}")
        st.stop()


# ---------------- DATA CLEANING ----------------

st.header("🧹 Data Cleaning")

original_rows = len(df)

duplicates = df.duplicated().sum()

df = df.drop_duplicates().copy()

numeric_columns = df.select_dtypes(
    include=np.number
).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

text_columns = df.select_dtypes(
    exclude=np.number
).columns

for col in text_columns:
    df[col] = df[col].fillna("Unknown")


c1, c2, c3 = st.columns(3)

c1.metric(
    "Original Rows",
    original_rows
)

c2.metric(
    "Clean Rows",
    len(df)
)

c3.metric(
    "Duplicates Removed",
    duplicates
)


# ---------------- DATA PREVIEW ----------------

st.subheader("👀 Dataset Preview")

st.dataframe(
    df,
    width="stretch"
)


# ---------------- REQUIRED COLUMNS ----------------

if "Date" not in df.columns or "Sales" not in df.columns:

    st.error(
        "❌ Dataset must contain at least 'Date' and 'Sales' columns."
    )

    st.info(
        "Required columns: Date, Sales"
    )

    st.stop()


# ---------------- DATE PROCESSING ----------------

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df = df.dropna(
    subset=["Date"]
).copy()

df["Month"] = (
    df["Date"]
    .dt.to_period("M")
    .astype(str)
)


# ---------------- KPI ----------------

total_sales = df["Sales"].sum()

total_orders = len(df)

average_sales = (
    total_sales / total_orders
    if total_orders > 0
    else 0
)

if "Profit" in df.columns:
    total_profit = df["Profit"].sum()
else:
    total_profit = 0


# ---------------- BUSINESS OVERVIEW ----------------

st.header("📌 Business Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "💰 Total Sales",
    f"{total_sales:,.0f}"
)

c2.metric(
    "📦 Total Orders",
    f"{total_orders:,}"
)

c3.metric(
    "📈 Average Sales",
    f"{average_sales:,.0f}"
)

c4.metric(
    "💵 Total Profit",
    f"{total_profit:,.0f}"
)

st.divider()


# ---------------- SALES TREND ----------------

st.header("📈 Sales Trend Analysis")

monthly_sales = (
    df.groupby("Month")["Sales"]
    .sum()
    .reset_index()
)

fig = px.line(
    monthly_sales,
    x="Month",
    y="Sales",
    markers=True,
    title="Monthly Sales Trend"
)

st.plotly_chart(
    fig,
    width="stretch"
)


# ---------------- PRODUCT ANALYSIS ----------------

if "Product" in df.columns:

    st.header("🛍️ Product Analysis")

    product_sales = (
        df.groupby("Product")["Sales"]
        .sum()
        .reset_index()
        .sort_values(
            "Sales",
            ascending=False
        )
    )

    fig = px.bar(
        product_sales,
        x="Product",
        y="Sales",
        title="Sales by Product"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ---------------- CATEGORY ANALYSIS ----------------

if "Category" in df.columns:

    st.header("📂 Category Analysis")

    category_sales = (
        df.groupby("Category")["Sales"]
        .sum()
        .reset_index()
    )

    fig = px.pie(
        category_sales,
        names="Category",
        values="Sales",
        title="Sales Distribution by Category"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ---------------- REGION ANALYSIS ----------------

if "Region" in df.columns:

    st.header("🌍 Regional Analysis")

    region_sales = (
        df.groupby("Region")["Sales"]
        .sum()
        .reset_index()
        .sort_values(
            "Sales",
            ascending=False
        )
    )

    fig = px.bar(
        region_sales,
        x="Region",
        y="Sales",
        title="Sales by Region"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ---------------- SALES PREDICTION ----------------

st.header("🔮 Sales Prediction")

daily_sales = (
    df.groupby("Date")["Sales"]
    .sum()
    .reset_index()
    .sort_values("Date")
)

daily_sales["Day_Number"] = np.arange(
    len(daily_sales)
)

if len(daily_sales) >= 2:

    X = daily_sales[["Day_Number"]]
    y = daily_sales["Sales"]

    model = LinearRegression()

    model.fit(X, y)

    future_days = 7

    last_day = daily_sales["Day_Number"].max()

    future_X = np.arange(
        last_day + 1,
        last_day + future_days + 1
    ).reshape(-1, 1)

    predictions = model.predict(
        future_X
    )

    prediction_df = pd.DataFrame({
        "Future Day": range(
            1,
            future_days + 1
        ),
        "Predicted Sales": predictions
    })

    prediction_df["Predicted Sales"] = (
        prediction_df["Predicted Sales"]
        .clip(lower=0)
    )

    st.dataframe(
        prediction_df,
        width="stretch"
    )

    fig = px.line(
        prediction_df,
        x="Future Day",
        y="Predicted Sales",
        markers=True,
        title="Next 7 Days Sales Prediction"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

else:

    st.warning(
        "⚠️ Not enough data for prediction."
    )


# ---------------- AI INSIGHTS ----------------

st.header("🤖 AI-Generated Business Insights")

insights = []

insights.append(
    f"💰 Total sales are {total_sales:,.0f}."
)


if "Product" in df.columns:

    product_totals = (
        df.groupby("Product")["Sales"]
        .sum()
    )

    best_product = product_totals.idxmax()

    best_product_sales = product_totals.max()

    insights.append(
        f"🏆 {best_product} is the best-performing "
        f"product with sales of "
        f"{best_product_sales:,.0f}."
    )


if "Category" in df.columns:

    category_totals = (
        df.groupby("Category")["Sales"]
        .sum()
    )

    best_category = category_totals.idxmax()

    insights.append(
        f"📂 {best_category} is the "
        f"top-performing category."
    )


if "Region" in df.columns:

    region_totals = (
        df.groupby("Region")["Sales"]
        .sum()
    )

    best_region = region_totals.idxmax()

    insights.append(
        f"🌍 {best_region} generated "
        f"the highest sales."
    )


if len(monthly_sales) >= 2:

    first_sales = monthly_sales.iloc[0]["Sales"]

    last_sales = monthly_sales.iloc[-1]["Sales"]

    if last_sales > first_sales:

        insights.append(
            "📈 Overall sales trend is increasing."
        )

    elif last_sales < first_sales:

        insights.append(
            "📉 Overall sales trend is decreasing."
        )

    else:

        insights.append(
            "➡️ Sales are relatively stable."
        )


for insight in insights:
    st.success(insight)


# ---------------- NATURAL LANGUAGE QUERY ----------------

st.header("💬 Ask Your Data")

question = st.text_input(
    "Ask a question about your data:",
    placeholder="Example: Which product has the highest sales?"
)


if question:

    q = question.lower()

    if (
        "highest sales" in q
        and "product" in q
        and "Product" in df.columns
    ):

        result = (
            df.groupby("Product")["Sales"]
            .sum()
            .idxmax()
        )

        st.success(
            f"🏆 Highest-selling product: {result}"
        )


    elif (
        "highest sales" in q
        and "category" in q
        and "Category" in df.columns
    ):

        result = (
            df.groupby("Category")["Sales"]
            .sum()
            .idxmax()
        )

        st.success(
            f"📂 Highest-selling category: {result}"
        )


    elif (
        "highest sales" in q
        and "region" in q
        and "Region" in df.columns
    ):

        result = (
            df.groupby("Region")["Sales"]
            .sum()
            .idxmax()
        )

        st.success(
            f"🌍 Highest-sales region: {result}"
        )


    elif "total sales" in q:

        st.success(
            f"💰 Total sales: {total_sales:,.0f}"
        )


    elif (
        "total profit" in q
        and "Profit" in df.columns
    ):

        st.success(
            f"💵 Total profit: {total_profit:,.0f}"
        )


    else:

        st.info(
            "Try: 'Which product has the highest sales?' "
            "or 'What are the total sales?'"
        )


# ---------------- PDF REPORT ----------------

st.header("📄 Business Report")


def generate_pdf():

    buffer = BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4

    y = height - 50

    pdf.setFont(
        "Helvetica-Bold",
        18
    )

    pdf.drawString(
        50,
        y,
        "AI Business Analytics Report"
    )

    y -= 25

    pdf.setFont(
        "Helvetica",
        11
    )

    pdf.drawString(
        50,
        y,
        "Developed by Tehmina Anwar"
    )

    y -= 40

    pdf.drawString(
        50,
        y,
        f"Total Sales: {total_sales:,.0f}"
    )

    y -= 25

    pdf.drawString(
        50,
        y,
        f"Total Orders: {total_orders:,}"
    )

    y -= 25

    pdf.drawString(
        50,
        y,
        f"Average Sales: {average_sales:,.0f}"
    )

    y -= 25

    pdf.drawString(
        50,
        y,
        f"Total Profit: {total_profit:,.0f}"
    )

    y -= 40

    pdf.setFont(
        "Helvetica-Bold",
        14
    )

    pdf.drawString(
        50,
        y,
        "Business Insights"
    )

    y -= 25

    pdf.setFont(
        "Helvetica",
        10
    )

    for insight in insights:

        clean_text = (
            insight
            .replace("💰", "")
            .replace("🏆", "")
            .replace("📂", "")
            .replace("🌍", "")
            .replace("📈", "")
            .replace("📉", "")
            .replace("➡️", "")
        )

        pdf.drawString(
            50,
            y,
            clean_text[:100]
        )

        y -= 20

        if y < 50:

            pdf.showPage()

            y = height - 50

    pdf.save()

    buffer.seek(0)

    return buffer


pdf_file = generate_pdf()

st.download_button(
    label="📥 Download PDF Report",
    data=pdf_file,
    file_name="Tehmina_Anwar_Business_Analytics_Report.pdf",
    mime="application/pdf",
    width="stretch"
)


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI Business Analytics Assistant | "
    "Python • Streamlit • Pandas • Machine Learning"
)

st.caption(
    "Developed by Tehmina Anwar"
)
