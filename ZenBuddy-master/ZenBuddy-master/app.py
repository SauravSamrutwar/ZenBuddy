import streamlit as st
import json
import pandas as pd
from difflib import get_close_matches  # For keyword matching
import faiss
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Load data files
@st.cache_data
def load_data():
    with open("data/knowledge.json", "r") as f:
        kb = json.load(f)
    contacts = pd.read_csv("data/contacts.csv")
    faqs = pd.read_csv("data/faqs.csv")
    with open("data/sample_tickets.json", "r") as f:
        tickets = json.load(f)
    with open("data/users.json", "r") as f:
        users = json.load(f)
    try:
        with open("data/progress.json", "r") as f:
            progress = json.load(f)
    except FileNotFoundError:
        progress = {}
    # Load AI components
    model = SentenceTransformer('all-MiniLM-L6-v2')
    topics = kb["topics"]
    texts = [t["title"] + " " + t["answer"] for t in topics]
    embeddings = model.encode(texts)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype('float32'))
    llm = pipeline("text-generation", model="distilgpt2")
    return kb, contacts, faqs, tickets, users, progress, model, index, llm

kb, contacts, faqs, tickets, users, progress, model, index, llm = load_data()

st.title("🧘 ZenBuddy - Your Onboarding Assistant")
st.write("Welcome! Ask questions, view contacts, or draft tickets. (Demo Mode)")

# Sidebar for user selection
st.sidebar.header("Select User")
user_options = {user["employee_id"]: user["name"] for user in users}
selected_id = st.sidebar.selectbox("Choose Employee ID", list(user_options.keys()))
selected_user = next(u for u in users if u["employee_id"] == selected_id)
st.sidebar.write(f"Logged in as: {selected_user['name']} ({selected_user['email']})")

# Tab 1: Chatbot (Knowledge Search)
tab1, tab2, tab3, tab4 = st.tabs(["💬 Ask ZenBuddy", "📞 Contacts", "❓ FAQs", "📧 Draft Ticket"])

with tab1:
    st.subheader("💬 Chat with ZenBuddy")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("Ask me anything about onboarding..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate AI response
        query_emb = model.encode([prompt])
        D, I = index.search(query_emb.astype('float32'), k=3)
        relevant = [kb["topics"][i] for i in I[0] if D[0][list(I[0]).index(i)] < 1.0]  # threshold for relevance
        if relevant:
            context = "\n".join([r["title"] + ": " + r["answer"] for r in relevant])
            llm_prompt = f"Based on the following information, answer the question: {prompt}\n\n{context}\n\nAnswer:"
            response = llm(llm_prompt, max_length=100, num_return_sequences=1)[0]['generated_text']
            # Clean response (remove prompt if repeated)
            response = response.replace(llm_prompt, "").strip()
        else:
            response = "Sorry, I couldn't find a match. Try rephrasing or check FAQs."

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})
        # Display assistant response in chat message container
        with st.chat_message("assistant"):
            st.markdown(response)

    # Onboarding Flows
    st.subheader("Onboarding Flows")
    user_progress = progress.get(selected_id, {})
    completed_steps = user_progress.get("completed_steps", [])
    for flow in kb["flows"]:
        with st.expander(flow["title"]):
            st.write(flow["description"])
            for step in flow["steps"]:
                initial_value = step in completed_steps
                st.checkbox(step, key=f"{flow['id']}_{step}", value=initial_value)

with tab2:
    st.subheader("Team Contacts")
    dept = st.selectbox("Filter by Department", ["All"] + list(contacts["department"].unique()))
    if dept == "All":
        st.dataframe(contacts)
    else:
        filtered = contacts[contacts["department"] == dept]
        st.dataframe(filtered)
        if not filtered.empty:
            email = filtered["email"].iloc[0]
            if st.button(f"Copy {dept} Email"):
                st.code(email)

with tab3:
    st.subheader("Frequently Asked Questions")
    st.dataframe(faqs)

with tab4:
    st.subheader("Auto-Draft Support Ticket")
    ticket_type = st.selectbox("Choose Type", [t["type"] for t in tickets])
    selected_ticket = next(t for t in tickets if t["type"] == ticket_type)
    subject = selected_ticket["subject"]
    template = selected_ticket["template"].replace("{Name}", selected_user["name"])
    st.write("**Subject:**", subject)
    st.text_area("Draft Body", template, height=150)
    if st.button("Copy to Clipboard (Demo)"):
        st.success("Email draft copied! In production, this would open your email client.")

# Calculate current progress based on checkboxes
completed = []
for flow in kb["flows"]:
    for step in flow["steps"]:
        key = f"{flow['id']}_{step}"
        if st.session_state.get(key, False):
            completed.append(step)
total_steps = sum(len(flow["steps"]) for flow in kb["flows"])
current_progress_pct = int((len(completed) / total_steps) * 100) if total_steps > 0 else 0

# Progress Tab (Bonus)
with st.expander("📊 Onboarding Progress"):
    st.metric("Progress %", f"{current_progress_pct}%")
    st.write("Completed Steps:", completed)
    if st.button("Save Progress"):
        progress[selected_id] = {"progress": current_progress_pct, "completed_steps": completed}
        with open("data/progress.json", "w") as f:
            json.dump(progress, f, indent=4)
        st.success("Progress saved!")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Demo Data: Synthetic & Safe. No real user data.")