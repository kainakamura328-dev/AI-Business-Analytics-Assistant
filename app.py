
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
import json

from sklearn.linear_model import LinearRegression
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO


# ============================================================
# AI BUSINESS ANALYTICS ASSISTANT
# Developed & Maintained by James Collins
# Original project attribution: Tehmina Anwar
# Generative AI: Cloudflare Workers AI
# ============================================================

st.set_page_config(
    page_title="AI Business Analytics Assistant",
    page_icon="📊",
    layout="wide"
)


# ---------------- HEADER ----------------

st.title("📊 AI Business Analytics Assistant")

st.markdown(
    "### 👨‍💻 Developed & Maintained by James Collins"
)

st.write(
    "Upload your business data and get automated analytics, "
    "visualizations, trend analysis, sales prediction and "
    "AI-assisted business insights."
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

    st.info(
        "📌 No file uploaded. Using sample_data.csv"
    )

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

        st.error(
            f"❌ File could not be read: {e}"
        )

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

    df[col] = df[col].fillna(
        df[col].median()
    )

text_columns = df.select_dtypes(
    exclude=np.number
).columns

for col in text_columns:

    df[col] = df[col].fillna("Unknown")


c1, c2, c3 = st.columns(3)

c1.metric("Original Rows", original_rows)
c2.metric("Clean Rows", len(df))
c3.metric("Duplicates Removed", duplicates)


# ---------------- DATA PREVIEW ----------------

st.subheader("👀 Dataset Preview")

st.dataframe(
    df,
    width="stretch"
)


# ---------------- REQUIRED COLUMNS ----------------

if "Date" not in df.columns or "Sales" not in df.columns:

    st.error(
        "❌ Dataset must contain Date and Sales columns."
    )

    st.info("Required columns: Date, Sales")

    st.stop()


# ---------------- DATE PROCESSING ----------------

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df["Sales"] = pd.to_numeric(
    df["Sales"],
    errors="coerce"
)

df = df.dropna(
    subset=["Date", "Sales"]
).copy()

if df.empty:

    st.error(
        "❌ No valid data remains after cleaning."
    )

    st.stop()


if "Profit" in df.columns:

    df["Profit"] = pd.to_numeric(
        df["Profit"],
        errors="coerce"
    ).fillna(0)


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

c1.metric("💰 Total Sales", f"{total_sales:,.0f}")
c2.metric("📦 Total Orders", f"{total_orders:,}")
c3.metric("📈 Average Sales", f"{average_sales:,.0f}")
c4.metric("💵 Total Profit", f"{total_profit:,.0f}")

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
        .sort_values("Sales", ascending=False)
    )

    fig = px.bar(
        product_sales,
        x="Product",
        y="Sales",
        title="Sales by Product"
    )

    st.plotly_chart(fig, width="stretch")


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

    st.plotly_chart(fig, width="stretch")


# ---------------- REGION ANALYSIS ----------------

if "Region" in df.columns:

    st.header("🌍 Regional Analysis")

    region_sales = (
        df.groupby("Region")["Sales"]
        .sum()
        .reset_index()
        .sort_values("Sales", ascending=False)
    )

    fig = px.bar(
        region_sales,
        x="Region",
        y="Sales",
        title="Sales by Region"
    )

    st.plotly_chart(fig, width="stretch")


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

    predictions = model.predict(future_X)

    prediction_df = pd.DataFrame({

        "Future Day": range(1, future_days + 1),

        "Predicted Sales": predictions

    })

    prediction_df["Predicted Sales"] = (
        prediction_df["Predicted Sales"].clip(lower=0)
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

    st.plotly_chart(fig, width="stretch")

else:

    st.warning(
        "⚠️ Not enough data for prediction."
    )


# ---------------- AUTOMATED BUSINESS INSIGHTS ----------------

st.header("📊 Automated Business Insights")

insights = []

insights.append(
    f"Total sales are {total_sales:,.2f}."
)


if "Product" in df.columns:

    product_totals = (
        df.groupby("Product")["Sales"].sum()
    )

    if not product_totals.empty:

        best_product = product_totals.idxmax()

        best_product_sales = product_totals.max()

        insights.append(
            f"{best_product} is the best-performing product "
            f"with sales of {best_product_sales:,.2f}."
        )


if "Category" in df.columns:

    category_totals = (
        df.groupby("Category")["Sales"].sum()
    )

    if not category_totals.empty:

        best_category = category_totals.idxmax()

        insights.append(
            f"{best_category} is the top-performing category."
        )


if "Region" in df.columns:

    region_totals = (
        df.groupby("Region")["Sales"].sum()
    )

    if not region_totals.empty:

        best_region = region_totals.idxmax()

        insights.append(
            f"{best_region} generated the highest sales."
        )


if len(monthly_sales) >= 2:

    first_sales = monthly_sales.iloc[0]["Sales"]
    last_sales = monthly_sales.iloc[-1]["Sales"]

    if last_sales > first_sales:

        insights.append(
            "Sales increased from the first to the latest month."
        )

    elif last_sales < first_sales:

        insights.append(
            "Sales decreased from the first to the latest month."
        )

    else:

        insights.append(
            "Sales were unchanged between the first and latest month."
        )


for insight in insights:
    st.success(insight)


# ============================================================
# CLOUDFLARE WORKERS AI CONFIGURATION
# ============================================================

CLOUDFLARE_MODEL = "@cf/openai/gpt-oss-120b"

CLOUDFLARE_API_URL = (
    "https://api.cloudflare.com/client/v4/accounts/"
    "{account_id}/ai/v1/chat/completions"
)


def get_cloudflare_credentials():

    try:

        account_id = st.secrets.get(
            "CLOUDFLARE_ACCOUNT_ID",
            ""
        )

        api_token = st.secrets.get(
            "CLOUDFLARE_API_TOKEN",
            ""
        )

        return account_id, api_token

    except Exception:

        return "", ""


def call_cloudflare_ai(messages):

    account_id, api_token = get_cloudflare_credentials()

    if not account_id or not api_token:

        raise ValueError(
            "Cloudflare Account ID or API Token is missing "
            "from Streamlit Secrets."
        )

    url = CLOUDFLARE_API_URL.format(
        account_id=account_id
    )

    headers = {

        "Authorization": f"Bearer {api_token}",

        "Content-Type": "application/json"

    }

    payload = {

        "model": CLOUDFLARE_MODEL,

        "messages": messages,

        "temperature": 0.2,

        "max_tokens": 1200

    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=90
    )

    if response.status_code != 200:

        try:
            error_data = response.json()

            error_message = json.dumps(
                error_data,
                ensure_ascii=False
            )[:1500]

        except ValueError:

            error_message = response.text[:1500]

        raise RuntimeError(
            f"Cloudflare API returned HTTP "
            f"{response.status_code}: {error_message}"
        )

    result = response.json()

    if not result.get("success", True):

        raise RuntimeError(
            "Cloudflare reported an unsuccessful AI request: "
            + json.dumps(
                result.get("errors", []),
                ensure_ascii=False
            )
        )

    choices = result.get("choices", [])

    if choices:

        answer = (
            choices[0]
            .get("message", {})
            .get("content", "")
        )

    else:

        answer = (
            result.get("result", {})
            .get("response", "")
        )

    if not answer:

        raise RuntimeError(
            "Cloudflare returned an empty AI response."
        )

    return answer


# ---------------- BUILD DATA CONTEXT ----------------

def build_ai_context():

    context = {

        "total_sales": float(total_sales),

        "total_orders": int(total_orders),

        "average_sales": float(average_sales),

        "total_profit": float(total_profit),

        "date_range": {

            "start": str(
                df["Date"].min().date()
            ),

            "end": str(
                df["Date"].max().date()
            )

        },

        "monthly_sales": monthly_sales.tail(12).to_dict(
            orient="records"
        )

    }

    for column in ["Product", "Category", "Region"]:

        if column in df.columns:

            summary = (
                df.groupby(column)["Sales"]
                .sum()
                .sort_values(ascending=False)
                .head(10)
            )

            context[column.lower() + "_sales"] = {

                str(key): float(value)

                for key, value in summary.items()

            }

    numeric_summary = (

        df.select_dtypes(include=np.number)

        .describe()

        .replace(
            [np.inf, -np.inf],
            np.nan
        )

        .fillna(0)

        .round(2)

        .to_dict()

    )

    context["numeric_summary"] = numeric_summary

    return context


# ============================================================
# GENERATIVE AI BUSINESS ASSISTANT
# ============================================================

st.header("🤖 Generative AI Business Assistant")

st.caption(
    "Ask questions in English or Korean about your business data."
)

account_id, api_token = get_cloudflare_credentials()

if not account_id or not api_token:

    st.warning(
        "Cloudflare AI is not configured. "
        "Check CLOUDFLARE_ACCOUNT_ID and "
        "CLOUDFLARE_API_TOKEN in Streamlit Secrets."
    )

else:

    st.info(
        "Connected configuration: Cloudflare Workers AI. "
        "The assistant uses aggregated information from your dataset."
    )

    st.caption(
        "Dataset summaries and questions are sent to Cloudflare. "
        "Do not upload confidential or personally identifiable information."
    )

    if "ai_chat_history" not in st.session_state:
        st.session_state.ai_chat_history = []

    # Session-level safety limit.
    # This is not an account-wide Cloudflare billing limit.
    if "ai_request_count" not in st.session_state:
        st.session_state.ai_request_count = 0

    MAX_SESSION_REQUESTS = 20

    st.caption(
        f"Session requests: "
        f"{st.session_state.ai_request_count}/"
        f"{MAX_SESSION_REQUESTS}"
    )

    for message in st.session_state.ai_chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


    question = st.chat_input(
        "Ask your business question..."
    )


    if question:

        if st.session_state.ai_request_count >= MAX_SESSION_REQUESTS:

            st.warning(
                "The session request limit has been reached. "
                "No further AI requests will be sent in this session."
            )

        else:

            st.session_state.ai_chat_history.append({

                "role": "user",

                "content": question

            })

            with st.chat_message("user"):
                st.markdown(question)


            system_prompt = """
You are a professional business intelligence
and data analytics assistant.

Analyze the supplied business dataset summary.

Rules:

1. Use only figures and information supplied in the dataset.
2. Never invent business figures, products or categories.
3. Distinguish verified observations from possible explanations.
4. Give practical recommendations supported by the data.
5. If information is insufficient, clearly say so.
6. Treat forecasts as estimates, not guaranteed results.
7. Answer in the same language as the user's question.
8. Use clear headings and concise explanations.
9. Do not claim to have analyzed raw records that were not supplied.
"""


            try:

                data_context = build_ai_context()

                messages = [

                    {
                        "role": "system",
                        "content": system_prompt
                    },

                    {
                        "role": "system",
                        "content": (
                            "Business dataset summary:\n"
                            + json.dumps(
                                data_context,
                                ensure_ascii=False,
                                default=str
                            )
                        )
                    }

                ]

                messages.extend(
                    st.session_state.ai_chat_history[-8:]
                )


                with st.chat_message("assistant"):

                    with st.spinner(
                        "Cloudflare AI is analyzing your business data..."
                    ):

                        answer = call_cloudflare_ai(messages)

                        st.markdown(answer)


                st.session_state.ai_chat_history.append({

                    "role": "assistant",

                    "content": answer

                })

                st.session_state.ai_request_count += 1


            except requests.exceptions.Timeout:

                st.error(
                    "Cloudflare AI request timed out. "
                    "Please try again later."
                )

            except requests.exceptions.RequestException as e:

                st.error(
                    "Could not connect to Cloudflare AI."
                )

                st.caption(
                    f"Technical details: {type(e).__name__}: {e}"
                )

            except Exception as e:

                st.error(
                    "The AI request could not be completed."
                )

                st.caption(
                    f"Technical details: {type(e).__name__}: {e}"
                )


    if st.button("🗑️ Clear AI Conversation"):

        st.session_state.ai_chat_history = []

        st.rerun()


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

    pdf.setFont("Helvetica-Bold", 18)

    pdf.drawString(
        50,
        y,
        "AI Business Analytics Report"
    )

    y -= 25

    pdf.setFont("Helvetica", 11)

    pdf.drawString(
        50,
        y,
        "Developed & Maintained by James Collins"
    )

    y -= 40

    pdf.drawString(
        50,
        y,
        f"Total Sales: {total_sales:,.2f}"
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
        f"Average Sales: {average_sales:,.2f}"
    )

    y -= 25

    pdf.drawString(
        50,
        y,
        f"Total Profit: {total_profit:,.2f}"
    )

    y -= 40

    pdf.setFont("Helvetica-Bold", 14)

    pdf.drawString(
        50,
        y,
        "Business Insights"
    )

    y -= 25

    pdf.setFont("Helvetica", 10)

    for insight in insights:

        clean_text = insight.encode(
            "ascii",
            "ignore"
        ).decode("ascii")

        pdf.drawString(
            50,
            y,
            clean_text[:100]
        )

        y -= 20

        if y < 50:

            pdf.showPage()

            y = height - 50

            pdf.setFont("Helvetica", 10)


    pdf.save()

    buffer.seek(0)

    return buffer


pdf_file = generate_pdf()

st.download_button(

    label="📥 Download PDF Report",

    data=pdf_file,

    file_name="James_Collins_Business_Analytics_Report.pdf",

    mime="application/pdf",

    width="stretch"

)


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "AI Business Analytics Assistant | "
    "Python • Streamlit • Pandas • Machine Learning • Generative AI"
)

st.caption(
    "Developed & Maintained by James Collins"
)
