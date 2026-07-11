import streamlit as st
import pandas as pd
import numpy as np

from laptop.train_model import train_model

# ===========================================================
# PAGE CONFIGURATION
# ===========================================================

st.set_page_config(
    page_title="Laptop Price Prediction & Recommendation",
    page_icon="💻",
    layout="wide"
)

# ===========================================================
# TRAIN MODEL
# ===========================================================

@st.cache_resource
def load_model():
    return train_model()

model, scaler, encoders, feature_names, df, accuracy = load_model()

# ===========================================================
# CUSTOM CSS
# ===========================================================

st.markdown("""
<style>

.main{
    background-color:#F5F7FA;
}

.title{
    text-align:center;
    font-size:45px;
    font-weight:bold;
    color:#1E3A8A;
}

.sub{
    text-align:center;
    color:gray;
    font-size:20px;
}

.card{
    padding:20px;
    border-radius:15px;
    background:white;
    box-shadow:0px 3px 10px rgba(0,0,0,0.15);
}

.footer{
    text-align:center;
    color:gray;
    margin-top:50px;
}

</style>
""", unsafe_allow_html=True)

# ===========================================================
# HEADER
# ===========================================================

st.markdown(
    '<div class="title">💻 Laptop Price Prediction & Recommendation System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub">Machine Learning using Gradient Boosting Regressor</div>',
    unsafe_allow_html=True
)

st.divider()

# ===========================================================
# SIDEBAR
# ===========================================================

st.sidebar.image(
    "https://cdn-icons-png.flaticon.com/512/179/179386.png",
    width=120
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "🏠 Home",
        "💰 Predict Laptop Price",
        "💻 Recommend Laptop"
    ]
)

st.sidebar.divider()

st.sidebar.success(f"""
Model Accuracy

R² Score : {accuracy:.2%}
""")

st.sidebar.info(f"""
Dataset Size

{len(df)} Laptops
""")

# ===========================================================
# HELPER FUNCTIONS
# ===========================================================

def get_classes(column):
    """Return all classes of a LabelEncoder."""
    return sorted(encoders[column].classes_)


def encode(column, value):
    """Encode a categorical value."""
    return encoders[column].transform([value])[0]


def clean_price(price):
    """Format price."""
    return f"₹ {price:,.0f}"


# ===========================================================
# FEATURE ORDER
# ===========================================================

FEATURE_ORDER = [
    "brand",
    "Model",
    "Rating",
    "processor_brand",
    "processor_tier",
    "num_cores",
    "num_threads",
    "ram_memory",
    "primary_storage_type",
    "primary_storage_capacity",
    "secondary_storage_type",
    "secondary_storage_capacity",
    "gpu_brand",
    "gpu_type",
    "is_touch_screen",
    "display_size",
    "resolution_width",
    "resolution_height",
    "OS",
    "year_of_warranty",
    "laptop_category"
]
# ===========================================================
# HOME PAGE
# ===========================================================

if page == "🏠 Home":

    st.header("Welcome 👋")

    col1, col2 = st.columns([2,1])

    with col1:

        st.markdown("""
### Smart Laptop Price Prediction & Recommendation System

This project predicts the approximate price of a laptop using
Machine Learning based on its hardware specifications.

The application can also recommend laptops according to the
user's preferred configuration.

### Main Features

✔ Laptop Price Prediction

✔ Laptop Recommendation

✔ Machine Learning Model

✔ Interactive Dashboard

✔ Beautiful Streamlit UI

✔ Real-Time Prediction

✔ Compare Laptop Specifications

✔ Budget Friendly Recommendations
        """)

    with col2:

        st.image(
            "https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=900",
            use_container_width=True
        )

    st.divider()

    # =======================================================
    # PROJECT WORKFLOW
    # =======================================================

    st.subheader("Project Workflow")

    st.markdown("""

### Step 1

User enters laptop specifications.

⬇

### Step 2

Dataset is cleaned and preprocessed.

⬇

### Step 3

Categorical values are Label Encoded.

⬇

### Step 4

Features are Standard Scaled.

⬇

### Step 5

Gradient Boosting Regressor predicts the laptop price.

⬇

### Step 6

Application recommends similar laptops from the dataset.

""")

    st.divider()

    # =======================================================
    # MODEL INFORMATION
    # =======================================================

    st.subheader("Model Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            label="Algorithm",
            value="Gradient Boosting"
        )

    with c2:
        st.metric(
            label="Accuracy",
            value=f"{accuracy:.2%}"
        )

    with c3:
        st.metric(
            label="Dataset Size",
            value=f"{len(df)}"
        )

    st.divider()

    # =======================================================
    # DATASET SUMMARY
    # =======================================================

    st.subheader("Dataset Summary")

    left, right = st.columns(2)

    with left:

        st.write("Dataset Shape")

        st.dataframe(
            pd.DataFrame({
                "Rows":[df.shape[0]],
                "Columns":[df.shape[1]]
            }),
            use_container_width=True
        )

    with right:

        st.write("Feature Names")

        st.dataframe(
            pd.DataFrame(feature_names, columns=["Features"]),
            use_container_width=True
        )

    st.divider()

    # =======================================================
    # SAMPLE DATA
    # =======================================================

    st.subheader("Sample Dataset")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.divider()

    # =======================================================
    # ABOUT
    # =======================================================

    st.subheader("About Project")

    st.write("""

This Machine Learning application predicts laptop prices using
hardware specifications such as RAM, Processor, GPU,
Storage, Display Size and Operating System.

The recommendation system filters laptops according to the
user's preferred configuration and budget.

The model is trained every time the application starts,
therefore no pickle (.pkl) files are required.

""")

    st.divider()

    st.markdown(
        """
        <div class='footer'>
        Developed using ❤️ Python, Streamlit & Scikit-Learn
        </div>
        """,
        unsafe_allow_html=True
    )

# ===========================================================
# PRICE PREDICTION PAGE
# ===========================================================

elif page == "💰 Predict Laptop Price":

    st.header("💰 Laptop Price Prediction")

    st.write("Enter the laptop specifications below.")

    col1, col2 = st.columns(2)

    # -------------------------
    # LEFT COLUMN
    # -------------------------

    with col1:

        brand = st.selectbox(
            "Brand",
            get_classes("brand")
        )

        model_name = st.selectbox(
            "Model",
            get_classes("Model")
        )

        rating = st.slider(
            "Rating",
            1.0,
            5.0,
            4.2,
            0.1
        )

        processor_brand = st.selectbox(
            "Processor Brand",
            get_classes("processor_brand")
        )

        processor_tier = st.selectbox(
            "Processor Tier",
            get_classes("processor_tier")
        )

        num_cores = st.number_input(
            "CPU Cores",
            1,
            32,
            8
        )

        num_threads = st.number_input(
            "CPU Threads",
            1,
            64,
            16
        )

        ram_memory = st.selectbox(
            "RAM",
            get_classes("ram_memory")
        )

        primary_storage_type = st.selectbox(
            "Primary Storage Type",
            get_classes("primary_storage_type")
        )

        primary_storage_capacity = st.selectbox(
            "Primary Storage Capacity",
            get_classes("primary_storage_capacity")
        )

        secondary_storage_type = st.selectbox(
            "Secondary Storage Type",
            get_classes("secondary_storage_type")
        )

    # -------------------------
    # RIGHT COLUMN
    # -------------------------

    with col2:

        secondary_storage_capacity = st.selectbox(
            "Secondary Storage Capacity",
            get_classes("secondary_storage_capacity")
        )

        gpu_brand = st.selectbox(
            "GPU Brand",
            get_classes("gpu_brand")
        )

        gpu_type = st.selectbox(
            "GPU Type",
            get_classes("gpu_type")
        )

        is_touch_screen = st.selectbox(
            "Touch Screen",
            get_classes("is_touch_screen")
        )

        display_size = st.number_input(
            "Display Size",
            10.0,
            20.0,
            15.6
        )

        resolution_width = st.number_input(
            "Resolution Width",
            1000,
            5000,
            1920
        )

        resolution_height = st.number_input(
            "Resolution Height",
            700,
            3000,
            1080
        )

        os_name = st.selectbox(
            "Operating System",
            get_classes("OS")
        )

        year_of_warranty = st.number_input(
            "Warranty (Years)",
            0,
            5,
            1
        )

        laptop_category = st.selectbox(
            "Laptop Category",
            get_classes("laptop_category")
        )

    st.divider()

    predict = st.button(
        "Predict Laptop Price",
        use_container_width=True
    )

    if predict:

        try:

            values = {
                "brand": encode("brand", brand),
                "Model": encode("Model", model_name),
                "Rating": rating,
                "processor_brand": encode("processor_brand", processor_brand),
                "processor_tier": encode("processor_tier", processor_tier),
                "num_cores": num_cores,
                "num_threads": num_threads,
                "ram_memory": encode("ram_memory", ram_memory),
                "primary_storage_type": encode("primary_storage_type", primary_storage_type),
                "primary_storage_capacity": encode("primary_storage_capacity", primary_storage_capacity),
                "secondary_storage_type": encode("secondary_storage_type", secondary_storage_type),
                "secondary_storage_capacity": encode("secondary_storage_capacity", secondary_storage_capacity),
                "gpu_brand": encode("gpu_brand", gpu_brand),
                "gpu_type": encode("gpu_type", gpu_type),
                "is_touch_screen": encode("is_touch_screen", is_touch_screen),
                "display_size": display_size,
                "resolution_width": resolution_width,
                "resolution_height": resolution_height,
                "OS": encode("OS", os_name),
                "year_of_warranty": year_of_warranty,
                "laptop_category": encode("laptop_category", laptop_category)
            }

            input_df = pd.DataFrame(
                [values],
                columns=FEATURE_ORDER
            )

            scaled = scaler.transform(input_df)

            prediction = model.predict(scaled)[0]

            st.success("Prediction Completed Successfully!")

            st.metric(
                "Estimated Laptop Price",
                clean_price(prediction)
            )

            st.subheader("Selected Specifications")

            st.dataframe(
                input_df,
                use_container_width=True
            )

        except Exception as e:

            st.error("Prediction Failed")

            st.exception(e)

# ===========================================================
# LAPTOP RECOMMENDATION PAGE
# ===========================================================

elif page == "💻 Recommend Laptop":

    st.header("💻 Laptop Recommendation System")

    st.write("Select your preferred specifications and budget.")

    # -------------------------------------------------------
    # FILTERS
    # -------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        brand = st.selectbox(
            "Brand",
            ["Any"] + sorted(df["brand"].astype(str).unique().tolist())
        )

        processor = st.selectbox(
            "Processor Tier",
            ["Any"] + sorted(df["processor_tier"].astype(str).unique().tolist())
        )

        ram = st.selectbox(
            "RAM",
            ["Any"] + sorted(df["ram_memory"].astype(str).unique().tolist())
        )

        storage = st.selectbox(
            "Primary Storage",
            ["Any"] + sorted(df["primary_storage_capacity"].astype(str).unique().tolist())
        )

    with col2:

        gpu = st.selectbox(
            "GPU",
            ["Any"] + sorted(df["gpu_type"].astype(str).unique().tolist())
        )

        operating_system = st.selectbox(
            "Operating System",
            ["Any"] + sorted(df["OS"].astype(str).unique().tolist())
        )

        category = st.selectbox(
            "Laptop Category",
            ["Any"] + sorted(df["laptop_category"].astype(str).unique().tolist())
        )

    # -------------------------------------------------------
    # PRICE RANGE
    # -------------------------------------------------------

    min_price = int(df["Price"].min())
    max_price = int(df["Price"].max())

    budget = st.slider(
        "Budget (₹)",
        min_price,
        max_price,
        (min_price, max_price)
    )

    st.divider()

    recommend = st.button(
        "Recommend Laptops",
        use_container_width=True
    )

    # -------------------------------------------------------
    # FILTER DATASET
    # -------------------------------------------------------

    if recommend:

        filtered = df.copy()

        if brand != "Any":
            filtered = filtered[
                filtered["brand"].astype(str) == brand
            ]

        if processor != "Any":
            filtered = filtered[
                filtered["processor_tier"].astype(str) == processor
            ]

        if ram != "Any":
            filtered = filtered[
                filtered["ram_memory"].astype(str) == ram
            ]

        if storage != "Any":
            filtered = filtered[
                filtered["primary_storage_capacity"].astype(str) == storage
            ]

        if gpu != "Any":
            filtered = filtered[
                filtered["gpu_type"].astype(str) == gpu
            ]

        if operating_system != "Any":
            filtered = filtered[
                filtered["OS"].astype(str) == operating_system
            ]

        if category != "Any":
            filtered = filtered[
                filtered["laptop_category"].astype(str) == category
            ]

        filtered = filtered[
            (filtered["Price"] >= budget[0]) &
            (filtered["Price"] <= budget[1])
        ]

        # -------------------------------------------------------
        # RESULTS
        # -------------------------------------------------------

        if filtered.empty:

            st.warning(
                "No laptops found for the selected specifications."
            )

        else:

            filtered = filtered.sort_values("Price")

            st.success(
                f"Found {len(filtered)} matching laptops."
            )

            display_columns = [
                "brand",
                "Model",
                "processor_brand",
                "processor_tier",
                "ram_memory",
                "primary_storage_capacity",
                "gpu_type",
                "display_size",
                "OS",
                "Price"
            ]

            st.subheader("Recommended Laptops")

            st.dataframe(
                filtered[display_columns],
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.subheader("Top 10 Cheapest Laptops")

            st.dataframe(
                filtered[display_columns].head(10),
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric(
                    "Minimum Price",
                    clean_price(filtered["Price"].min())
                )

            with c2:
                st.metric(
                    "Average Price",
                    clean_price(filtered["Price"].mean())
                )

            with c3:
                st.metric(
                    "Maximum Price",
                    clean_price(filtered["Price"].max())
                )

