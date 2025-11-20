import streamlit as st
from generate import generate_recommendation

# Page config
st.set_page_config(page_title="AI Book Recommender", page_icon="📚")

# Title and description
st.title("📚 AI Book Recommender")
st.markdown("""
Ask for a book recommendation based on your Goodreads library. 
I can help you find your next read from your 'to-read' list or suggest something new!
""")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("What kind of book are you looking for?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = generate_recommendation(prompt)
                st.markdown(response)
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"An error occurred: {e}")
