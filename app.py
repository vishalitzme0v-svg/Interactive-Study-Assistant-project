
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
import gradio as gr

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)

# Define assistant personalities
personalities = {
    "Friendly": (
        "You are a friendly study assistant. "
        "Explain concepts using simple English and easy examples."
    ),
    "Academic": (
        "You are an academic study assistant. "
        "Provide accurate, formal, and well-structured explanations."
    )
}


# Study assistant function
def study_assistant(question, personality):

    config = types.GenerateContentConfig(
        system_instruction=personalities[personality],
        max_output_tokens=2000,
        temperature=0.7
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=question,
        config=config
    )

    return response.text


# Create Gradio interface
demo = gr.Interface(
    fn=study_assistant,
    inputs=[
        gr.Textbox(
            lines=3,
            placeholder="Enter your study question here...",
            label="Question"
        ),
        gr.Radio(
            choices=list(personalities.keys()),
            value="Friendly",
            label="Personality"
        )
    ],
    outputs=gr.Textbox(
        lines=5,
        label="Response"
    ),
    title="Interactive Study Assistant",
    description="Ask a question and choose your assistant's personality."
)

# Launch the application
demo.launch(server_name="0.0.0.0", root_path="/gradio")
