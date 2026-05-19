import streamlit as st
import re
import io
import zipfile
from pathlib import Path

# IMPORTANT: Import your compiled LangGraph chatbot from your backend file
from blog_backend import chatbot

# Set page configuration
st.set_page_config(
    page_title="AI Technical Blog Generator", 
    page_icon="✍️", 
    layout="wide"
)

st.title("✍️ AI Technical Blog Generator")
st.markdown("Generate professional technical blogs with AI-powered research and custom DALL-E 3 illustrations.")

# Main input area
topic = st.text_input(
    "What should the blog post be about?", 
    placeholder="e.g., The Future of Multimodal LLMs in 2026"
)

if st.button("Generate Blog Post", type="primary", use_container_width=True):
    if not topic.strip():
        st.warning("⚠️ Please enter a topic.")
    else:
        with st.status("🤖 Orchestrating your blog...", expanded=True) as status:
            try:
                st.write("1. Running LangGraph Workflow (Research & Writing)...")
                final_state = chatbot.invoke({"topic": topic})
                
                st.write("2. Finalizing Assets...")
                status.update(label="✨ Generation complete!", state="complete", expanded=False)
                
                # Extract data from state
                # Note: I used .get() with fallbacks to prevent "KeyError"
                final_md = final_state.get("final_str") or final_state.get("merged_md")
                plan = final_state.get("plan")
                blog_title = plan.blog_title if plan else topic
                
                # Create safe filenames
                safe_title = re.sub(r'[\\/*?:"<>|]', "", blog_title)
                md_filename = f"{safe_title.replace(' ', '_')}.md"

                # --- ZIP LOGIC STARTS HERE ---
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
                    # 1. Add the Markdown file
                    zip_file.writestr(md_filename, final_md)
                    
                    # 2. Add the images folder
                    # We look for the folder created by your backend
                    images_dir = Path("images")
                    if images_dir.exists():
                        for img_path in images_dir.iterdir():
                            if img_path.is_file():
                                # This puts them in a folder called 'images' inside the ZIP
                                zip_file.write(img_path, arcname=f"images/{img_path.name}")
                
                zip_buffer.seek(0)
                # --- ZIP LOGIC ENDS HERE ---

                st.success("Your blog package is ready!")
                
                # Preview
                st.markdown("### 📄 Preview")
                with st.container(height=500, border=True):
                    st.markdown(final_md)
                    
                # The New Download Button
                st.download_button(
                    label="📦 Download Blog Package (Markdown + Images)",
                    data=zip_buffer,
                    file_name=f"{safe_title}_package.zip",
                    mime="application/zip",
                    use_container_width=True
                )

            except Exception as e:
                status.update(label="❌ Generation Failed", state="error")
                st.error(f"Error: {str(e)}")