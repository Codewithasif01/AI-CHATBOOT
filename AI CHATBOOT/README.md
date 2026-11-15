# 🤖 Multi-Model AI Chatbot (University Project)

A clean, responsive, and easy-to-explain AI Chatbot web application built with **Streamlit** and Python. It supports real-time streaming responses from **Anthropic Claude** and **Google Gemini**, maintains conversation memory, provides full personality customization, and automatically matches the language the user writes in (Urdu, Roman Urdu, and English).

---

## 🌟 Key Features

1. **Dual AI Provider Integration:**
   - **Anthropic Claude:** Claude 3.5 Sonnet, Claude 3.5 Haiku, and Claude 3 Opus via the official `anthropic` SDK.
   - **Google Gemini:** Gemini 1.5 Flash, Gemini 1.5 Pro, and Gemini 2.0 Flash via `google-generativeai`.
   - Seamlessly switch providers and models anytime directly from the sidebar.

2. **Real-Time Word-by-Word Streaming:**
   - Instant response streaming using Python generator functions and Streamlit's `st.write_stream()`.

3. **Conversation Memory:**
   - Remembers previous dialogue using `st.session_state` so users can ask follow-up questions naturally.

4. **Automatic Multilingual Matching (English, Urdu, Roman Urdu):**
   - The bot detects and answers in the exact language or dialect the user types in:
     - **English:** Answers in clear English.
     - **Roman Urdu:** Answers in natural Roman Urdu (e.g., *"Aap ka sawal bohot accha hai..."*).
     - **اردو (Urdu Script):** Answers in fluent Urdu typography.

5. **Configurable Sidebar Controls:**
   - **Model Selector:** Choose between Claude and Gemini models.
   - **Personality / System Prompt Editor:** Customize the bot's behavior in real time.
   - **Creativity (Temperature) Slider:** Tune randomness from `0.0` (factual/deterministic) to `1.0` (creative).
   - **API Key Manager:** Automatically reads from `.env` or allows live key input/override.

6. **Chat History Export:**
   - Download the full conversation transcript as a clean `.txt` file with timestamps.

7. **Robust Error Handling:**
   - Friendly visual alerts (`st.error`) for missing API keys, invalid credentials (401), rate limits (429), or network dropouts.

---

## 📂 Project Structure

```text
AI CHATBOOT/
├── app.py              # Main Streamlit web application & AI logic
├── requirements.txt    # Python dependencies list
├── .env.example        # Template for API keys
├── .env                # Your private API keys (never commit to git)
└── README.md           # Documentation, presentation guide, and architecture
```

---

## 🚀 Quick Setup & Installation

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12 installed on your machine.
- An API key for Anthropic Claude or Google Gemini (or both).

### 2. Clone or Open the Project Directory
Open your terminal or PowerShell and navigate to the project directory:
```bash
cd "c:\Users\WWC\Desktop\AI CHATBOOT"
```

### 3. Create and Activate a Virtual Environment (Recommended)
```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure API Keys
1. Copy `.env.example` to create a new file named `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and paste your API key(s):
   ```env
   # Anthropic Claude API Key (https://console.anthropic.com/settings/keys)
   ANTHROPIC_API_KEY=your_actual_anthropic_api_key_here

   # Google Gemini API Key (https://aistudio.google.com/app/apikey)
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```
*(Note: You can also enter or override keys directly in the sidebar inside the running app!)*

### 6. Run the Application
```bash
streamlit run app.py
```
Streamlit will automatically open your default browser at `http://localhost:8501`.

---

## 🎓 Presentation / Viva Guide: "How It Works"

When explaining this project to professors or examiners, you can break it down into **4 clear layers**:

1. **Presentation Layer (Streamlit UI):**
   - Streamlit re-renders the script on user interaction.
   - `st.chat_input` captures the user's prompt.
   - `st.chat_message` creates chat bubbles for both the user and assistant.
   - The sidebar allows real-time tuning of temperature, models, and system prompts.

2. **State Management (`st.session_state`):**
   - Web applications are stateless by default. We use `st.session_state.messages` to store a persistent list of dictionaries containing `role`, `content`, and `timestamp`.
   - On every rerun, previous messages are replayed onto the screen.

3. **Backend Logic & Routing (`app.py`):**
   - When the user sends a message, `get_response()` checks the selected provider.
   - It packages the entire conversation history along with the system prompt and temperature.
   - It delegates to either `get_claude_stream()` or `get_gemini_stream()`.

4. **Streaming AI APIs:**
   - Instead of waiting 5–10 seconds for the entire answer to generate, the app uses Python **generators** (`yield`).
   - Text chunks stream from Claude's SSE (Server-Sent Events) or Gemini's chunk stream and appear on screen immediately with `st.write_stream()`.

---

## 📊 Architecture Diagram

```mermaid
flowchart TD
    User([👤 User]) -->|Types Question| UI["🖥️ Streamlit UI (st.chat_input)"]
    UI -->|Stores in st.session_state| State[("💾 Conversation Memory")]
    UI -->|Triggers get_response()| Backend["⚙️ Python Backend (app.py)"]
    
    Backend -->|Check Provider| Router{"Provider Switch"}
    
    Router -->|Anthropic Selected| Claude["⚡ Anthropic Claude API\n(client.messages.stream)"]
    Router -->|Gemini Selected| Gemini["✨ Google Gemini API\n(model.generate_content stream)"]
    
    Claude -->|Yields Chunks| StreamHandler["🌊 Streamlit Stream Handler (st.write_stream)"]
    Gemini -->|Yields Chunks| StreamHandler
    
    StreamHandler -->|Real-time Word-by-Word Output| User
```

---

## 🌐 Multilingual Testing Examples

Try asking questions in various languages to test the prompt intelligence:

| Language | Example Prompt | Expected AI Behavior |
| :--- | :--- | :--- |
| **English** | *"What are the primary differences between CPU and GPU?"* | Clear technical explanation in English. |
| **Roman Urdu** | *"Machine learning ki types simple alfaaz mein samjha dein."* | Explains Supervised, Unsupervised, and RL in natural Roman Urdu. |
| **Urdu (اردو)** | *"کمپیوٹر سائنس میں الگورتھم کی کیا اہمیت ہے؟"* | Formal, well-structured explanation in Urdu script. |

---

## 🛡️ Error Handling Details

The application features proactive defensive coding:
- **Missing API Key:** Caught before sending any API request; guides the user to set up `.env` or sidebar.
- **Authentication Failure (401):** Displays clear guidance that the key is invalid or expired.
- **Rate Limiting (429):** Informs the user when free tier quotas are exhausted.
- **Network Failures:** Warns gracefully if internet drops or API servers cannot be reached.

---

## 📜 License
Developed for educational and academic project purposes. Free to modify and extend!
