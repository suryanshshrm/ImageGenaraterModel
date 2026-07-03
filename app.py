import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from PIL import Image
import streamlit as st

# Load .env file
load_dotenv()

# Hugging Face Token
HF_TOKEN = os.getenv("HF_TOKEN")

# Model
model_id = "stabilityai/stable-diffusion-xl-base-1.0"

# Client
client = InferenceClient(
    model=model_id,
    token=HF_TOKEN
)

# Generate Image Function
def generate_image(prompt):
    image = client.text_to_image(prompt)
    return image

# Streamlit UI
st.set_page_config(
    page_title="AI Image Generator",
    page_icon="🎨",
    layout="centered"
)

st.title("🎨 AI Image Generator")
st.write("Enter your prompt and generate AI images")

prompt = st.text_area(
    "Enter Image Prompt",
    placeholder="A futuristic city at sunset..."
)

if st.button("Generate Image"):
    if prompt:
        with st.spinner("Generating Image..."):
            try:
                image = generate_image(prompt)
                st.image(image, caption="Generated Image")

                image.save("generated_image.png")

                with open("generated_image.png", "rb") as file:
                    st.download_button(
                        label="Download Image",
                        data=file,
                        file_name="generated_image.png",
                        mime="image/png"
                    )

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please enter a prompt.")