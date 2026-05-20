import streamlit as st
import requests
import re # We need this to make the filename safe

st.title("✍️ AI Technical Blog Generator")
topic = st.text_input("Enter Topic:")

if st.button("Generate"):
    with st.spinner("Writing and generating images..."):
        
        # 1. The payload key MUST match the FastAPI BaseModel exactly
        payload = {"topic": topic}
        
        # 2. Send the POST request
        response = requests.post("http://127.0.0.1:8000/chat", json=payload)
        
        # 3. Check if the server accepted it (Status Code 200 = OK)
        if response.status_code == 200:
            blog_text = response.json().get("message")
            
            # Show the preview on screen
            st.markdown("### 📄 Preview")
            with st.container(height=500, border=True):
                st.markdown(blog_text)
            
            # --- NEW DOWNLOAD FEATURE ---
            # Create a clean filename from the user's topic
            safe_title = re.sub(r'[\\/*?:"<>|]', "", topic)
            filename = f"{safe_title.replace(' ', '_')}.md"
            
            # The actual download button
            st.download_button(
                label="⬇️ Download Markdown File",
                data=blog_text,
                file_name=filename,
                mime="text/markdown",
                use_container_width=True
            )
            
        else:
            # If it throws a 422 (or any other error), print the actual error to the screen!
            st.error(f"Server Error {response.status_code}: {response.json()}")