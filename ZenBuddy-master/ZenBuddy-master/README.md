# 🧘 ZenBuddy - AI Onboarding Assistant

ZenBuddy is an AI-powered onboarding companion designed to streamline the onboarding process for new employees at Zensar. It provides real-time chatbot assistance, contact lookups, FAQ access, automated ticket drafting, and progress tracking.

## Features

- **AI Chatbot**: Conversational interface using vector search and LLM for intelligent responses to onboarding questions.
- **Knowledge Base**: Embedded FAQs and policies for quick access.
- **Contact Directory**: Searchable team contacts by department.
- **Ticket Drafting**: Auto-generate support emails for IT/HR issues.
- **Progress Tracking**: Interactive checklists for onboarding milestones with save functionality.

## Tech Stack

- **Frontend**: Streamlit
- **AI Engine**: Hugging Face Transformers (DistilGPT-2)
- **Vector Database**: FAISS
- **Embeddings**: Sentence Transformers
- **Hosting**: Streamlit Community Cloud

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/zenbuddy.git
   cd zenbuddy
   ```

2. Install dependencies:
   ```bash
   pip install -r data/requirements.txt
   ```

3. Run the app:
   ```bash
   streamlit run data/app.py
   ```

## Deployment

The app is deployed on Streamlit Community Cloud. To deploy your own version:

1. Push this code to a GitHub repository.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub repo and deploy the `master` branch.

## Demo Data

All data is synthetic and safe for demo purposes. No real user or company information is included.

## Team

- Bhoomi Rathi
- Saurav Samrutwar
- Vishal Vishwakarma
- Shubham Solanki

## License

Demo project for Zensar Technologies.
