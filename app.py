
import os
import joblib
import pandas as pd
import streamlit as st

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# CUSTOM DASHBOARD STYLING
# =====================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #0E1117;
    color: #FAFAFA;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1 {
    color: #60A5FA !important;
    font-weight: 700 !important;
}

h2, h3 {
    color: #E5E7EB !important;
    font-weight: 600 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #161B22;
    border-right: 1px solid #30363D;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #161B22;
    border: 1px solid #30363D;
    padding: 18px;
    border-radius: 12px;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #60A5FA;
    font-weight: 700;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 18px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

/* Input fields */
.stSelectbox,
.stNumberInput,
.stSlider {
    border-radius: 8px;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #30363D;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #30363D;
}

/* Info messages */
.stAlert {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "Telco-Customer-Churn.csv"
)

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR,
    "models",
    "preprocessor.pkl"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "tuned_random_forest.pkl"
)

# =====================================================
# 3. LOAD DATASET AND TRAINED MODELS
# =====================================================

try:
    df = pd.read_csv(DATA_PATH)

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    model = joblib.load(MODEL_PATH)

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Error loading project files: {error}")
    st.stop()


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("📊 Churn Intelligence")

st.sidebar.write("Customer Retention Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Customer Prediction",
        "Batch Prediction",
        "Churn Analytics",
        "Feature Importance"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Customer Churn Prediction using Machine Learning"
)


# =====================================================
# 5. DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    st.title("📊 Customer Churn Intelligence")

    st.subheader(
        "Welcome to the Customer Retention Dashboard"
    )

    st.write(
        "Use Machine Learning to identify customers "
        "who may leave the telecom company."
    )

    st.divider()

    total_customers = len(df)

    churned_customers = (df["Churn"] == "Yes").sum()

    retained_customers = (df["Churn"] == "No").sum()

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    retention_rate = (
        retained_customers / total_customers
    ) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    col4.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    st.divider()

    st.subheader("Project Overview")

    st.write("""
    This project uses Machine Learning to predict
    customer churn in the telecommunications industry.

    **Key features of this application:**

    - Customer churn prediction
    - Churn probability estimation
    - Customer risk classification
    - Personalized retention recommendations
    - Customer churn analytics
    - Feature importance analysis
    """)

    st.info(
        "Navigate through the sidebar to explore "
        "the different sections of the application."
    )


# =====================================================
# 6. CUSTOMER PREDICTION
# =====================================================

elif page == "Customer Prediction":

    st.title("🔍 Customer Churn Prediction")

    st.write(
        "Enter customer information to analyze "
        "their potential churn risk."
    )

    st.divider()

    st.header("Customer Information")

    with st.form("customer_form"):

        col1, col2 = st.columns(2)

        # ---------------------------------------------
        # LEFT COLUMN
        # ---------------------------------------------

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1]
            )

            partner = st.selectbox(
                "Has Partner?",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Has Dependents?",
                ["Yes", "No"]
            )

            tenure = st.slider(
                "Tenure (Months)",
                0,
                72,
                12
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        # ---------------------------------------------
        # RIGHT COLUMN
        # ---------------------------------------------

        with col2:

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=840.0
            )

        submitted = st.form_submit_button(
            "Analyze Customer Churn",
            use_container_width=True
        )

    # ---------------------------------------------
    # CUSTOMER PREDICTION LOGIC
    # ---------------------------------------------

    if submitted:

        customer_data = pd.DataFrame([{

            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges

        }])

        # Preprocess customer information

        processed_data = preprocessor.transform(
            customer_data
        )

        # Predict churn

        prediction = model.predict(
            processed_data
        )[0]

        # Calculate churn probability
        # Find the probability belonging to class 1

        churn_class_index = list(model.classes_).index(1)

        probabilities = model.predict_proba(
            processed_data
        )[0]

        churn_probability = (
            probabilities[churn_class_index] * 100
        )

        st.divider()

        st.header("Customer Churn Prediction")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:

                st.error(
                    "Customer is likely to churn"
                )

            else:

                st.success(
                    "Customer is likely to stay"
                )

        with result_col2:

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )

        # Risk classification

        if churn_probability >= 70:

            risk = "High Risk"

            st.error(
                f"Risk Category: {risk}"
            )

        elif churn_probability >= 40:

            risk = "Medium Risk"

            st.warning(
                f"Risk Category: {risk}"
            )

        else:

            risk = "Low Risk"

            st.success(
                f"Risk Category: {risk}"
            )

        st.progress(
            min(100, max(0, int(churn_probability)))
        )

        st.caption(
            "Prediction uses a 50% classification threshold. "
            "Risk categories use separate 40% and 70% thresholds."
        )

        # ---------------------------------------------
        # RETENTION RECOMMENDATIONS
        # ---------------------------------------------

        st.divider()

        st.header(
            "💡 Customer Retention Recommendations"
        )

        recommendations = []

        if contract == "Month-to-month":

            recommendations.append(
                "Offer a discount for switching to "
                "a one-year or two-year contract."
            )

        if monthly_charges >= 80:

            recommendations.append(
                "Review monthly charges and offer "
                "a suitable personalized discount."
            )

        if tenure <= 12:

            recommendations.append(
                "Provide a welcome benefit or loyalty "
                "reward to improve engagement."
            )

        if tech_support == "No":

            recommendations.append(
                "Offer a technical support package "
                "to improve customer experience."
            )

        if online_security == "No":

            recommendations.append(
                "Recommend an online security package."
            )

        if payment_method == "Electronic check":

            recommendations.append(
                "Encourage the customer to use "
                "automatic payment methods."
            )

        if prediction == 1:

            st.warning(
                "This customer is predicted to churn. "
                "Prioritize retention outreach."
            )

        if recommendations:

            for i, recommendation in enumerate(
                recommendations, 1
            ):

                st.write(
                    f"{i}. {recommendation}"
                )

        else:

            st.success(
                "No specific retention action was "
                "triggered by the current customer profile."
            )

        # Display entered information

        with st.expander("View Customer Details"):

            st.dataframe(
                customer_data,
                use_container_width=True
            )

# =====================================================
# 7. BATCH CUSTOMER CHURN PREDICTION
# =====================================================

elif page == "Batch Prediction":

    st.title("📂 Batch Customer Churn Prediction")

    st.write(
        "Upload a CSV file containing customer information "
        "to predict churn for multiple customers."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            batch_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Customer Data")

            st.write(
                f"Total records: {len(batch_data)}"
            )

            st.dataframe(
                batch_data.head(),
                use_container_width=True
            )

            # Required model features
            required_columns = list(
                preprocessor.feature_names_in_
            )

            missing_columns = [
                column for column in required_columns
                if column not in batch_data.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif st.button(
                "Predict All Customers",
                use_container_width=True
            ):

                # Select columns in training order
                batch_features = batch_data[
                    required_columns
                ].copy()

                # Convert TotalCharges to numeric
                batch_features["TotalCharges"] = (
                    pd.to_numeric(
                        batch_features["TotalCharges"],
                        errors="coerce"
                    ).fillna(0)
                )

                # Preprocess all customers
                processed_batch = preprocessor.transform(
                    batch_features
                )

                # Predict churn
                batch_predictions = model.predict(
                    processed_batch
                )

                batch_probabilities = model.predict_proba(
                    processed_batch
                )

                churn_class_index = list(
                    model.classes_
                ).index(1)

                churn_probability = (
                    batch_probabilities[:, churn_class_index]
                    * 100
                )

                # Create results
                results = batch_data.copy()

                results["Churn_Prediction"] = [
                    "Yes" if value == 1 else "No"
                    for value in batch_predictions
                ]

                results["Churn_Probability"] = (
                    churn_probability.round(2)
                )

                results["Risk_Category"] = [
                    "High Risk" if p >= 70
                    else "Medium Risk" if p >= 40
                    else "Low Risk"
                    for p in churn_probability
                ]

                st.success(
                    "Batch prediction completed successfully!"
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # Summary metrics
                st.subheader("Batch Prediction Summary")

                total = len(results)

                predicted_churn = (
                    batch_predictions == 1
                ).sum()

                predicted_stay = (
                    batch_predictions == 0
                ).sum()

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Customers", total)

                col2.metric(
                    "Predicted Churn",
                    int(predicted_churn)
                )

                col3.metric(
                    "Predicted Stay",
                    int(predicted_stay)
                )

                # Download predictions
                csv_results = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_results,
                    file_name="customer_churn_predictions.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(
                f"Unable to process the uploaded file: {error}"
            )


# =====================================================
# 7. CUSTOMER CHURN ANALYTICS
# =====================================================

elif page == "Churn Analytics":

    st.title("📈 Customer Churn Analytics")

    st.write(
        "Explore customer churn patterns "
        "and retention statistics."
    )

    st.divider()

    # Calculate KPIs

    total_customers = len(df)

    churned_customers = (
        df["Churn"] == "Yes"
    ).sum()

    retained_customers = (
        df["Churn"] == "No"
    ).sum()

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    retention_rate = (
        retained_customers / total_customers
    ) * 100

    # Display KPI cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    col4.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    st.divider()

    # Customer churn distribution

    st.subheader(
        "Customer Churn Distribution"
    )

    churn_counts = df["Churn"].value_counts()

    st.bar_chart(
        churn_counts
    )

    # Contract-wise churn analysis

    st.subheader(
        "Contract-wise Churn Analysis"
    )

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"]
    )

    st.bar_chart(
        contract_churn
    )

    # Contract-wise churn percentage

    st.subheader(
        "Contract-wise Churn Percentage"
    )

    contract_churn_rate = (
        pd.crosstab(
            df["Contract"],
            df["Churn"],
            normalize="index"
        ) * 100
    )

    st.bar_chart(
        contract_churn_rate
    )

    st.caption(
        "These analytics describe the original dataset, "
        "not predictions for individual customers."
    )


# =====================================================
# 8. FEATURE IMPORTANCE
# =====================================================

elif page == "Feature Importance":

    st.title(
        "📊 Important Factors Influencing Churn"
    )

    st.write(
        "Explore which features contribute most "
        "to the Random Forest model's predictions."
    )

    st.divider()

    # Extract feature names

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    # Extract model feature importance

    importance_values = (
        model.feature_importances_
    )

    # Check dimensions

    if len(feature_names) != len(importance_values):

        st.error(
            "Feature names and importance values "
            "do not match."
        )

    else:

        # Create importance DataFrame

        importance_df = pd.DataFrame({

            "Feature": feature_names,

            "Importance": importance_values

        })

        # Sort by importance

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        # Select top 10 features

        top_features = importance_df.head(10)

        # Display chart

        st.subheader(
            "Top 10 Important Features"
        )

        st.bar_chart(
            top_features.set_index("Feature")[
                "Importance"
            ],
            horizontal=True
        )

        # Display table

        st.subheader(
            "Feature Importance Details"
        )

        st.dataframe(
            top_features.reset_index(drop=True),
            use_container_width=True
        )

        # Download report

        csv_data = importance_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Feature Importance CSV",
            data=csv_data,
            file_name="feature_importance.csv",
            mime="text/csv"
        )

    st.info(
        "Feature importance shows how the model uses "
        "features. It does not establish causation "
        "or the direction of an individual feature's effect."
    )
