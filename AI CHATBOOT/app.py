"""
=============================================================================
AI Chatbot Web Application (Streamlit)
-----------------------------------------------------------------------------
A complete, production-ready AI chatbot developed with Streamlit.
Supports Anthropic Claude and Google Gemini APIs with streaming responses,
conversation memory, multilingual support (English, Urdu, Roman Urdu),
personality customization, and chat export functionality.

Tech Stack:
- Python 3.10+
- Streamlit
- Anthropic Claude API (`anthropic`)
- Google Gemini API (`google-generativeai`)
- python-dotenv
=============================================================================
"""

import os
from datetime import datetime
from typing import Generator, List, Dict, Any

import streamlit as st
from dotenv import load_dotenv

# Import AI Providers
try:
    import anthropic
except ImportError:
    anthropic = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# =============================================================================
# 1. APPLICATION & ENVIRONMENT SETUP
# =============================================================================

# Load environment variables from .env file
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Conversational Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished, academic presentation look
st.markdown("""
<style>
    /* Main container styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 900px;
    }
    /* Header subtitle styling */
    .sub-title {
        color: #6c757d;
        font-size: 1.05rem;
        margin-top: -15px;
        margin-bottom: 25px;
    }
    /* Sidebar header styling */
    .sidebar-header {
        font-weight: 700;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
    }
    /* Info badges */
    .model-badge {
        background-color: #f0f2f6;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 12px;
    }
    /* Welcome banner */
    .welcome-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border: 1px solid #dee2e6;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# 2. SESSION STATE MANAGEMENT
# =============================================================================

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, respectful, and highly capable AI assistant for a university project. "
    "Crucial Instruction: You MUST always respond in the exact same language or dialect that the user writes in. "
    "- If the user communicates in Urdu script (e.g. اردو), respond in natural Urdu script. "
    "- If the user writes in Roman Urdu (e.g. 'Aap kaise hain?', 'Mujhe AI samjhao'), respond naturally in Roman Urdu. "
    "- If the user writes in English, respond in clear English. "
    "- If the user mixes languages, reply in the same natural blended tone. "
    "Maintain context throughout the conversation and keep explanations clear and structured."
)

def init_session() -> None:
    """Initialize conversation history and default configurations in session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT


# =============================================================================
# 3. AI STREAMING BACKEND FUNCTIONS
# =============================================================================

def get_claude_stream(
    api_key: str,
    model_name: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float
) -> Generator[str, None, None]:
    """
    Stream text responses from Anthropic Claude API.
    
    Args:
        api_key: Anthropic API Key
        model_name: Model identifier (e.g., claude-3-5-sonnet-20241022)
        system_prompt: Guiding personality/instructions for the assistant
        messages: List of prior messages formatted with 'role' and 'content'
        temperature: Sampling temperature (0.0 to 1.0)
        
    Yields:
        Chunks of generated text
    """
    if anthropic is None:
        raise ImportError("The 'anthropic' package is not installed. Please install it using: pip install anthropic")

    client = anthropic.Anthropic(api_key=api_key)
    
    # Format messages for Claude: only 'user' and 'assistant' roles are valid
    claude_messages = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in messages
        if msg["role"] in ("user", "assistant")
    ]
    
    with client.messages.stream(
        model=model_name,
        max_tokens=2048,
        temperature=temperature,
        system=system_prompt,
        messages=claude_messages
    ) as stream:
        for text in stream.text_stream:
            yield text


def get_gemini_stream(
    api_key: str,
    model_name: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float
) -> Generator[str, None, None]:
    """
    Stream text responses from Google Gemini API.
    
    Args:
        api_key: Google Gemini API Key
        model_name: Model identifier (e.g., gemini-flash-latest)
        system_prompt: System instruction for the assistant
        messages: Full conversation history
        temperature: Sampling temperature (0.0 to 1.0)
        
    Yields:
        Chunks of generated text
    """
    if genai is None:
        raise ImportError("The 'google-generativeai' package is not installed. Please install it using: pip install google-generativeai")

    genai.configure(api_key=api_key)
    
    # Configure model with system prompt and generation settings
    generation_config = genai.types.GenerationConfig(
        temperature=temperature,
        max_output_tokens=2048
    )
    
    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=system_prompt,
        generation_config=generation_config
    )
    
    # Convert previous messages into Gemini's history structure (roles: 'user' and 'model')
    gemini_history = []
    # All messages except the last one constitute the prior conversation history
    for msg in messages[:-1]:
        role = "user" if msg["role"] == "user" else "model"
        gemini_history.append({"role": role, "parts": [msg["content"]]})
        
    chat = model.start_chat(history=gemini_history)
    latest_user_message = messages[-1]["content"]
    
    response = chat.send_message(latest_user_message, stream=True)
    for chunk in response:
        if chunk.text:
            yield chunk.text


def get_response(
    provider: str,
    model_name: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float
) -> Generator[str, None, None]:
    """
    Unified response generator that routes to the appropriate AI provider.
    """
    if provider == "Anthropic Claude":
        return get_claude_stream(api_key, model_name, system_prompt, messages, temperature)
    elif provider == "Google Gemini":
        return get_gemini_stream(api_key, model_name, system_prompt, messages, temperature)
    else:
        raise ValueError(f"Unsupported AI Provider: {provider}")


# =============================================================================
# 4. CHAT HISTORY EXPORT UTILITY
# =============================================================================

def format_chat_history_for_download(messages: List[Dict[str, str]], provider: str, model: str) -> str:
    """Format conversation messages into a neat plain-text report for download."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 60,
        " AI CHATBOT - CONVERSATION EXPORT",
        f" Export Date/Time : {timestamp}",
        f" Active Provider  : {provider}",
        f" Active Model     : {model}",
        "=" * 60,
        ""
    ]
    
    for i, msg in enumerate(messages, 1):
        role_label = "USER" if msg["role"] == "user" else "AI ASSISTANT"
        msg_time = msg.get("timestamp", "N/A")
        lines.append(f"[{i}] {role_label} ({msg_time}):")
        lines.append(f"{msg['content']}")
        lines.append("-" * 50)
        
    lines.append("\nEnd of chat session transcript.")
    return "\n".join(lines)


# =============================================================================
# 5. MAIN APPLICATION CONTROLLER
# =============================================================================

def main():
    # Initialize session state variables
    init_session()

    # -------------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("<div class='sidebar-header'>⚙️ Configuration Panel</div>", unsafe_allow_html=True)
        st.caption("Customize your AI provider, model, and personality parameters.")
        st.divider()

        # 1. AI Provider Selection
        provider = st.selectbox(
            "Select AI Provider",
            options=["Anthropic Claude", "Google Gemini"],
            index=0,
            help="Switch between Anthropic Claude and Google Gemini APIs."
        )

        # 2. Model Selection based on Provider
        if provider == "Anthropic Claude":
            model_options = {
                "Claude 3.5 Sonnet (Best Quality)": "claude-3-5-sonnet-20241022",
                "Claude 3.5 Haiku (Fast & Responsive)": "claude-3-5-haiku-20241022",
                "Claude 3 Opus (Deep Reasoning)": "claude-3-opus-20240229"
            }
            selected_model_label = st.selectbox("Select Model", list(model_options.keys()), index=0)
            selected_model = model_options[selected_model_label]
            env_key_name = "ANTHROPIC_API_KEY"
            api_key_env = os.getenv(env_key_name, "").strip()
            key_placeholder = "sk-ant-..."
            docs_url = "https://console.anthropic.com/settings/keys"
        else:
            model_options = {
                "Gemini 1.5 Flash (Super Fast)": "gemini-flash-latest",
                "Gemini 1.5 Pro (High Capability)": "gemini-1.5-pro",
                "Gemini 2.0 Flash": "gemini-2.0-flash"
            }
            selected_model_label = st.selectbox("Select Model", list(model_options.keys()), index=0)
            selected_model = model_options[selected_model_label]
            env_key_name = "GEMINI_API_KEY"
            api_key_env = os.getenv(env_key_name, "").strip()
            key_placeholder = "AIzaSy..."
            docs_url = "https://aistudio.google.com/app/apikey"

        # 3. API Key Input (Prefilled from .env if present, otherwise manual input)
        with st.expander("🔑 API Key Settings", expanded=not bool(api_key_env)):
            if api_key_env:
                st.success(f"✓ `{env_key_name}` loaded from .env")
                override_key = st.text_input(
                    "Override Key (Optional)",
                    type="password",
                    placeholder="Leave blank to use .env key"
                ).strip()
                active_api_key = override_key if override_key else api_key_env
            else:
                st.warning(f"No `{env_key_name}` found in .env file.")
                active_api_key = st.text_input(
                    f"Enter {provider} API Key",
                    type="password",
                    placeholder=key_placeholder
                ).strip()
                st.caption(f"[Get an API Key here]({docs_url})")

        st.divider()

        # 4. Temperature Slider
        temperature = st.slider(
            "Creativity (Temperature)",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
            help="Lower values make the output deterministic and factual; higher values make it more creative."
        )

        # 5. Editable System Prompt (Bot Personality)
        st.markdown("##### 🎭 Bot Personality (System Prompt)")
        custom_system_prompt = st.text_area(
            label="Editable prompt instructions:",
            value=st.session_state.system_prompt,
            height=130,
            help="Define how the bot behaves and instructs multilingual replies (Urdu, Roman Urdu, English)."
        )
        st.session_state.system_prompt = custom_system_prompt

        st.divider()

        # 6. Action Buttons: Download & Clear
        st.markdown("##### 📁 Session Actions")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Clear Chat", use_container_width=True, help="Reset conversation history"):
                st.session_state.messages = []
                st.rerun()

        with col2:
            chat_text = format_chat_history_for_download(
                st.session_state.messages,
                provider=provider,
                model=selected_model
            )
            file_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="📥 Download",
                data=chat_text,
                file_name=f"chat_history_{file_timestamp}.txt",
                mime="text/plain",
                use_container_width=True,
                disabled=len(st.session_state.messages) == 0,
                help="Export conversation to a text file"
            )

        st.divider()
        st.caption("🎓 **University Project Demo**\nBuilt with Streamlit • Anthropic • Gemini")

    # -------------------------------------------------------------------------
    # MAIN CHAT INTERFACE
    # -------------------------------------------------------------------------
    st.title("🤖 Multi-Model AI Assistant")
    st.markdown(
        "<div class='sub-title'>Ask questions in <b>English</b>, <b>Roman Urdu</b>, or <b>اردو (Urdu)</b>. "
        "The bot will match your language automatically.</div>",
        unsafe_allow_html=True
    )

    # Active configuration pill
    st.markdown(
        f"<div class='model-badge'>Provider: <b>{provider}</b> | Model: <b>{selected_model}</b> | Temp: <b>{temperature}</b></div>",
        unsafe_allow_html=True
    )

    # Display empty state welcome card when there are no messages
    if len(st.session_state.messages) == 0:
        st.markdown("""
        <div class='welcome-card'>
            <h4>👋 Welcome to your AI Assistant!</h4>
            <p>Start a conversation below or try asking in different languages:</p>
            <ul>
                <li><b>English:</b> <i>"Explain quantum computing in simple bullet points."</i></li>
                <li><b>Roman Urdu:</b> <i>"Artificial Intelligence kya hai aur yeh future mein education ko kaise badal sakti hai?"</i></li>
                <li><b>Urdu:</b> <i>"مشین لرننگ اور ڈیپ لرننگ میں بنیادی فرق کیا ہے؟"</i></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Render previous conversation history from session_state
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # -------------------------------------------------------------------------
    # CHAT INPUT & RESPONSE GENERATION
    # -------------------------------------------------------------------------
    user_prompt = st.chat_input("Type your message here... / اپنا پیغام یہاں درج کریں...")

    if user_prompt:
        # Validate that an API key is provided
        if not active_api_key:
            st.error(
                f"⚠️ **Missing API Key!**\n\n"
                f"Please provide a valid **{provider}** API key.\n"
                f"- Add `{env_key_name}=your_key_here` to your `.env` file, or\n"
                f"- Enter it directly in the sidebar under **🔑 API Key Settings**."
            )
            return

        current_time = datetime.now().strftime("%H:%M:%S")

        # 1. Store and display user message
        st.session_state.messages.append({
            "role": "user",
            "content": user_prompt,
            "timestamp": current_time
        })
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # 2. Generate and stream assistant response
        with st.chat_message("assistant"):
            try:
                # Show loading spinner while preparing the stream
                with st.spinner("AI is thinking... / سوچ رہا ہے..."):
                    response_stream = get_response(
                        provider=provider,
                        model_name=selected_model,
                        api_key=active_api_key,
                        system_prompt=st.session_state.system_prompt,
                        messages=st.session_state.messages,
                        temperature=temperature
                    )
                    
                    # Stream the response chunk by chunk to the UI
                    full_response = st.write_stream(response_stream)

                # 3. Store assistant message in session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "timestamp": datetime.now().strftime("%H:%M:%S")
                })

            except Exception as e:
                # Friendly and informative error handling
                error_message = str(e)
                
                # Check for common error types
                if "authentication" in error_message.lower() or "api_key" in error_message.lower() or "401" in error_message:
                    st.error(f"❌ **Authentication Failed**: Invalid or expired {provider} API key. Please check your key in `.env` or sidebar.")
                elif "rate_limit" in error_message.lower() or "429" in error_message:
                    st.error(f"⏳ **Rate Limit Exceeded**: You have sent too many requests or hit the free quota limit. Please wait a moment and try again.")
                elif "connection" in error_message.lower() or "timeout" in error_message.lower():
                    st.error(f"🌐 **Network Error**: Unable to reach {provider} servers. Please check your internet connection.")
                else:
                    st.error(f"⚠️ **API Error ({provider})**: {error_message}")


if __name__ == "__main__":
    main()
