## Step 00 - Import of the packages

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import numpy as np

try:
    from ydata_profiling import ProfileReport
    from streamlit_pandas_profiling import st_profile_report
    PROFILING_AVAILABLE = True
except ModuleNotFoundError:
    PROFILING_AVAILABLE = False

st.set_page_config(
    page_title="Diabetes Dataset Dashboard 🩺",
    layout="centered",
    page_icon="🩺",
)


## Step 01 - Setup
st.sidebar.title("Diabetes Dataset Explorer 🩺")
page = st.sidebar.selectbox("Select Page",["Introduction 📘","Visualization 📊", "Automated Report 📑"])


#st.video("video.mp4")

st.image("diabetes.jpg")

st.write("   ")
st.write("   ")
st.write("   ")
df = pd.read_csv("diabetes.csv")


## Step 02 - Load dataset
if page == "Introduction 📘":

    st.subheader("01 Introduction 📘")

    st.markdown("##### Data Preview")
    rows = st.slider("Select a number of rows to display",5,20,5)
    st.dataframe(df.head(rows))

    st.markdown("##### Missing values")
    missing = df.isnull().sum()
    st.write(missing)

    if missing.sum() == 0:
        st.success("✅ No missing values found")
    else:
        st.warning("⚠️ you have missing values")

    st.markdown("##### 📈 Summary Statistics")
    if st.button("Show Describe Table"):
        st.dataframe(df.describe())

elif page == "Visualization 📊":

    ## Step 03 - Data Viz
    st.subheader("02 Data Viz")

    col_x = st.selectbox("Select X-axis variable",df.columns,index=0)
    col_y = st.selectbox("Select Y-axis variable",df.columns,index=1)

    # Aggregate by X so bar/line show one bar per X value; Y-axis = mean(Y) so scale matches selection
    n_unique_x = df[col_x].nunique()
    if col_x != col_y:
        chart_df = df.groupby(col_x, as_index=False)[col_y].mean()
        chart_df = chart_df.rename(columns={col_y: f"{col_y} (mean)"})
    elif col_x == col_y and n_unique_x <= 15:
        chart_df = df.groupby(col_x).size().reset_index()
        chart_df.columns = [col_x + " (category)", "Count"]
    else:
        chart_df = df[[col_x]].copy()
        chart_df[col_x + " (Y)"] = df[col_y].values
        chart_df = chart_df.rename(columns={col_x: col_x + " (X)"})
        chart_df = chart_df.sort_values(by=chart_df.columns[0])

    # Streamlit uses the DataFrame index as X-axis; set first column as index so axes match selection
    chart_display = chart_df.set_index(chart_df.columns[0])

    # When Y is binary (e.g. Outcome), we plot mean(Y) = proportion, so values are 0–1
    if col_x != col_y and df[col_y].nunique() == 2:
        st.caption(f"**Y-axis** = mean of **{col_y}** (proportion of 1s, so values between 0 and 1)")

    tab1, tab2, tab3 = st.tabs(["Bar Chart 📊","Line Chart 📈","Correlation Heatmap 🔥"])

    with tab1:
        st.subheader("Bar Chart")
        st.bar_chart(chart_display, use_container_width=True)

    with tab2:
        st.subheader("Line Chart")
        st.line_chart(chart_display, use_container_width=True)


    with tab3:
        st.subheader("Correlation Matrix")
        df_numeric = df.select_dtypes(include=np.number)

        fig_corr, ax_corr = plt.subplots(figsize=(18,14))
        # create the plot, in this case with seaborn 
        sns.heatmap(df_numeric.corr(),annot=True,fmt=".2f",cmap='coolwarm')
        ## render the plot in streamlit 
        st.pyplot(fig_corr)

elif page == "Automated Report 📑":
    st.subheader("03 Automated Report")
    if not PROFILING_AVAILABLE:
        st.warning("The automated report requires `ydata-profiling` and `streamlit-pandas-profiling`. Install them with: `pip install ydata-profiling streamlit-pandas-profiling`")
    else:
        if st.button("Generate Report"):
            with st.spinner("Generating report..."):
                profile = ProfileReport(df, title="Diabetes Dataset Report", explorative=True, minimal=True)
                st_profile_report(profile)

            export = profile.to_html()
            st.download_button(label="📥 Download full Report", data=export, file_name="diabetes_dataset_report.html", mime="text/html")
