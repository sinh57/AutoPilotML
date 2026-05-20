import streamlit as st
st.set_page_config(layout="wide", initial_sidebar_state="expanded")

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from ydata_profiling import ProfileReport
from streamlit_ydata_profiling import st_profile_report


from ml.imputation import CustomImputer
from ml.filtration import DataFiltration
from ml.machine_learning import MLModeling
from ml.encoding import CustomEncoding
from ml.normalization import CustomNormalizer
from ml.evaluation import CustomEvaluation

import warnings
warnings.filterwarnings("ignore")


st.markdown(
    """
    <style>
        section[data-testid="stSidebar"] {
            width: 500px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


class AutoPilotML():

    def __init__(self):
        st.markdown("# AutoPilotML Playground! 🚀")
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

        if uploaded_file is not None:
            self.data = pd.read_csv(uploaded_file)
            self.is_data_available = True
        else:
            self.is_data_available = False

    def run(self):

        status = st.markdown("#### Status: Reading Dataset...")
        st.divider()

        st.sidebar.title('Shrink-it Config ⚙️')
        st.sidebar.write("Choose the configurations below:")
        st.sidebar.divider()

        # =================== READ DATA ===================
        st.sidebar.title('Reading Data:')
        c1, c2 = st.sidebar.columns(2)

        show_original_data = c1.toggle(label='Show', key="show original dataset", value=False)
        show_data_profiling = c2.toggle(label='Analysis', key="show profiler results", value=False)

        st.sidebar.write("Note: Keep the Analysis OFF if you are not analyzing the data.")

        if show_original_data:
            try:
                st.markdown(f"#### Original Data: {self.data.shape}")
                st.write(self.data.head())
                st.divider()
                self.is_data_available = True
            except:
                self.is_data_available = False

        # =========================================================
        # 🔥 DATA ANALYSIS + DOWNLOAD FEATURE (ADDED HERE)
        # =========================================================
        if self.is_data_available and show_data_profiling:

            st.markdown("### Data Analysis Results & Visualizations:")

            profile = ProfileReport(
                self.data,
                title="Pandas Profiling Report",
                minimal=True,
                explorative=True
            )

            st_profile_report(profile, navbar=True)

            # ================= SAVE HTML REPORT =================
            report_path = "data_analysis_report.html"
            profile.to_file(report_path)

            # ================= DOWNLOAD BUTTON =================
            with open(report_path, "rb") as f:
                st.download_button(
                    label="📥 Download Data Analysis Report",
                    data=f,
                    file_name="data_analysis_report.html",
                    mime="text/html"
                )

        else:
            status.markdown("#### Status: Please upload dataset...")

        # ================= DATA FILTRATION =================
        if self.is_data_available:

            st.sidebar.divider()
            st.sidebar.title('Understanding Data:')

            show_filter_results = st.sidebar.toggle(label='Show', key="show data filtered results")

            filter = DataFiltration(self.data)
            X, y, id_column = filter.filter_data(status)

            if show_filter_results:
                st.markdown("### Filtered Data:")
                c1, c2 = st.columns(2)
                c1.write(f"Independent Features: {X.shape}")
                c1.write(X.head(5))
                c2.write(f"Dependent Features: {y.shape}")
                c2.write(y.head(5))
                st.divider()

            if id_column and id_column != "none":
                X = X.drop([id_column], axis=1)

            # ================= IMPUTATION =================
            st.sidebar.divider()
            st.sidebar.title('Missing Imputation:')
            show_imputation_results = st.sidebar.toggle(label='Show', key="missing values show")

            imputer = CustomImputer()
            X = imputer.execute_missing_value_imputation(X, status)

            if show_imputation_results:
                st.markdown(f"### Imputed Dataset: {X.shape}")
                st.write(X)

            # ================= ENCODING =================
            st.sidebar.divider()
            st.sidebar.title('Encoding Data:')
            show_encoded_results = st.sidebar.toggle(label='Show', key="encoded data show")

            encoder = CustomEncoding(X, status)
            X = encoder.encode()

            if show_encoded_results:
                st.markdown(f"### Encoded Dataset: {X.shape}")
                st.write(X)

            # ================= NORMALIZATION =================
            st.sidebar.divider()
            st.sidebar.title('Normalize Data:')
            show_normalized_results = st.sidebar.toggle(label='Show', key="normalized data show")

            normalizer = CustomNormalizer(X, status)
            X = normalizer.normalize()

            if show_normalized_results:
                st.markdown(f"### Normalized Dataset: {X.shape}")
                st.write(X)

            # ================= SPLIT =================
            st.sidebar.divider()
            st.sidebar.title('Splitting Data:')

            train_split = st.sidebar.slider('Training data (%):', 1, 99, 75)
            test_size = (100 - train_split) / 100

            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=42
            )

            # ================= ML =================
            st.sidebar.divider()
            st.sidebar.title('Machine Learning:')

            show_ml_results = st.sidebar.toggle(label='Show Training Results')

            if show_ml_results:
                c1, c2 = st.sidebar.columns(2)
                show_predictions = c1.toggle(label='Show Predictions')
                show_plot = c2.checkbox("Plot")

            ml_modeling = MLModeling(X_train, X_test, y_train, y_test)
            predictions_dict, category = ml_modeling.compute_ML()

            # ================= EVALUATION =================
            eval = CustomEvaluation(y_test, predictions_dict, X_train.shape[1], category)
            matrix_table = eval.evaluate()

            if show_ml_results:
                st.markdown(f"### Evaluation Metrics Table: ({category.capitalize()} Models)")
                st.write(matrix_table)
                st.divider()

                if show_predictions:
                    st.markdown(f"### Predictions: ({len(predictions_dict)})")
                    st.write(predictions_dict)
                    st.divider()

                if show_plot:
                    st.line_chart(matrix_table.transpose())

            # ================= MODEL DOWNLOAD =================
            if os.path.exists("models") and len(os.listdir("models")) > 0:
                st.sidebar.divider()
                st.sidebar.title("Download Model")

                model_files = os.listdir("models")
                selected_model = st.sidebar.selectbox("Choose model", model_files)

                with open(f"models/{selected_model}", "rb") as f:
                    st.sidebar.download_button(
                        label="Download Model",
                        data=f,
                        file_name=selected_model,
                        mime="application/octet-stream"
                    )


if __name__ == "__main__":
    st.divider()
    skt = AutoPilotML()
    skt.run()