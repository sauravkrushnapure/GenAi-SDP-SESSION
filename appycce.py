import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="GenAI Project", layout="wide")

st.title("Welcome to the GenAI Project!")
st.write("This is a simple Streamlit app to demonstrate the use of GenAI.")

st.markdown("### HELLO WELCOME")

name = st.text_input("Enter your name:")

if st.button("Submit"):
    if name:
        st.success(f"Hello, {name}! Welcome to the GenAI Project!")
    else:
        st.warning("Please enter your name before submitting.")

# Prevent random dataframe regeneration every rerun
if "random_df" not in st.session_state:
    st.session_state.random_df = pd.DataFrame(
        np.random.rand(10, 5),
        columns=['A', 'B', 'C', 'D', 'E']
    )

st.subheader("Random Data Charts")

st.line_chart(st.session_state.random_df)
st.bar_chart(st.session_state.random_df)

# Sidebar
st.sidebar.title("Navigation")

# IMPORTANT: Replace this with local image file for better performance
st.image("https://upload.wikimedia.org/wikipedia/en/3/3c/Chris_Hemsworth_as_Thor.jpg")

st.subheader("Demo Video")
with st.expander("🎥 Watch Demo Video"):
    st.video("https://www.youtube.com/watch?v=RzH5P-f4abg")

# CSV Upload
st.subheader("Upload CSV File")

upload_csv = st.file_uploader("Upload a CSV file", type=["csv"])

if upload_csv is not None:
    uploaded_df = pd.read_csv(upload_csv)
    st.dataframe(uploaded_df)
    
    st.header("Data Visualization")
    st.subheader("Bar Chart")
    
    st.markdown("**bold**, *italic*, `code`, [link](https://streamlit.io)")
    st.code("for i in range(5):\n    print(i)", language="python")

    st.text_input_

   
   


