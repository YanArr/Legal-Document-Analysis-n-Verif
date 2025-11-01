import streamlit as st
import requests
import pandas as pd # Make sure you have pandas installed (pip install pandas)
import io

# URL of your local FastAPI endpoint
API_URL = "http://127.0.0.1:8000/api/v1/analyze_document"

# --- 1. Streamlit Page Setup ---
st.set_page_config(
    page_title="Legal AI Analyzer",
    page_icon="⚖️", # Adds a "favicon"
    layout="wide"
)

# --- 6. Custom CSS for styling ---
# We will inject this to make things look nicer
def local_css(file_name):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        # In case style.css is missing, create it
        with open("style.css", "w") as f:
            f.write("""
            .clause-tag {
                background-color: #e0f3ff;
                color: #004085;
                border: 1px solid #b8daff;
                padding: 5px 10px;
                border-radius: 15px;
                display: inline-block;
                font-weight: 500;
                font-size: 0.9em;
            }
            
            .stMetric {
                border-radius: 10px;
                padding: 15px;
                background-color: #f8f9fa;
                border: 1px solid #eee;
            }
            """)
        # Try applying it again
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Apply the custom CSS
local_css("style.css")


# --- Main App UI ---
st.title("⚖️ Legal Document Analyzer")
st.write("Upload a PDF to analyze its composition and classify its clauses.")

# --- File Uploader ---
uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

# The checkbox for 'summarize=true/false' has been removed
st.write("---")

if uploaded_file is not None:
    files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    
    # We always call the main API_URL now
    request_url = API_URL
    
    with st.spinner(f'Analyzing "{uploaded_file.name}"... This may take a minute...'):
        try:
            # Make the POST request to your API
            response = requests.post(request_url, files=files, timeout=600) 
            
            if response.status_code == 200:
                data = response.json()
                
                st.success('Analysis Complete!')
                
                # --- Metrics & Columns ---
                st.write(f"### Analysis for: `{data['filename']}`")
                col1, col2 = st.columns(2)
                col1.metric("Original Text Length", f"{data['original_text_length']:,} chars")
                col2.metric("Clauses Found", f"{data['analysis']['segment_count']}")
                
                st.divider()

                # --- Tabs for Summary, Chart, and Details ---
                clauses = data['analysis']['classified_clauses']
                
                if not clauses:
                    st.warning("No clauses were found or classified.")
                else:
                    # Prepare data for the chart
                    df = pd.DataFrame(clauses)
                    clause_counts = df['clause_type'].value_counts()
                    
                    # Create Tabs
                    tab1, tab2 = st.tabs(["Analysis Overview", "Clause-by-Clause Detail"])
                    
                    with tab1:
                        # --- (MODIFIED) ADDED THE SUMMARY BACK ---
                        st.subheader("Document Summary")
                        # Check if the summary field contains an error
                        if "Error" in data['summary']:
                            st.error(f"Summary failed: {data['summary']}")
                        else:
                            st.write(data['summary'])
                        # --- (END MODIFIED SECTION) ---
                        
                        st.divider()
                        st.subheader("Document Composition")
                        st.write("This chart shows the count of each clause type found in the document.")
                        st.bar_chart(clause_counts)
                    
                    with tab2:
                        st.subheader("Clause Details")
                        st.write("Click on any clause title to see its classification.")
                        
                        # Iterate and display each classified clause
                        for clause in clauses:
                            with st.expander(f"**{clause['title']}**"):
                                st.markdown(f'<div class="clause-tag">**Clause Type:** {clause["clause_type"]}</div>', unsafe_allow_html=True)
                                st.caption(f"Classification Confidence: {clause['confidence'] * 100:.2f}%")
            
            # --- Error Handling ---
            elif response.status_code == 404:
                st.error("Error: Could not find the API endpoint.")
            else:
                st.error(f"An error occurred (Status Code: {response.status_code}):")
                st.json(response.json())
                
        except requests.exceptions.ConnectionError:
            st.error("Connection Error: Could not connect to the API.")
            st.write("Please make sure your FastAPI server (`main.py`) is running.")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")

else:
    st.info('Please upload a PDF document to begin analysis.')