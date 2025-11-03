import os
import requests  # To send HTTP requests to Ollama
import json      # To work with JSON data
import chromadb  # Our vector "memory" database
import uuid      # To create unique IDs for our memories
from flask import Flask, request, jsonify  # The web server
from flask_cors import CORS                # To allow our HTML to talk to this server

# --- 1. SETUP ---

# Initialize our Flask app (the server)
app = Flask(__name__)
# Allow our 'index.html' file to make requests to this server
CORS(app)

# Define the addresses for our local Ollama models
OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"

# Initialize our "memory" database (ChromaDB)
# This creates a folder named 'db' in your project to store memories
db_path = os.path.join(os.path.dirname(__file__), 'db')
client = chromadb.PersistentClient(path=db_path)

# Create a "collection" (like a table) to store our conversation memories
# If it already exists, it will just use the existing one.
collection = client.get_or_create_collection(name="conversation_history")


# --- 2. HELPER FUNCTIONS (The "Tools") ---

def get_embedding(text):
    """
    This function turns any piece of text into a "vector" (a list of numbers)
    using our local 'all-minilm:l6-v2' model.
    """
    payload = {
        "model": "all-minilm:l6-v2",
        "prompt": text
    }
    response = requests.post(OLLAMA_EMBED_URL, json=payload)
    response.raise_for_status()  # Raise an error if the request failed
    return response.json()["embedding"]

def find_relevant_memories(prompt_text, n_results=3):
    """
    This function finds the 'n' most relevant past memories for a new prompt.
    """
    if collection.count() == 0:
        return []  # Return empty list if the database is empty

    # 1. Turn the user's new prompt into a vector
    prompt_embedding = get_embedding(prompt_text)
    
    # 2. Search the "memory" database for the most similar vectors
    results = collection.query(
        query_embeddings=[prompt_embedding],
        n_results=n_results
    )
    
    # 3. Return the original text of those memories
    return results['documents'][0]

def save_memory(user_prompt, ai_response):
    """
    This function saves a new conversation turn to our "memory" database.
    """
    # 1. We save the *full* interaction
    interaction_text = f"User: {user_prompt}\nAI: {ai_response}"
    
    # 2. Turn that text into an embedding (vector)
    interaction_embedding = get_embedding(interaction_text)
    
    # 3. Save it to the database with a unique ID
    # Using str(uuid.uuid4()) ensures every memory has a unique name
    collection.add(
        embeddings=[interaction_embedding],
        documents=[interaction_text],
        ids=[str(uuid.uuid4())]
    )
    print(f"--- Saved new memory: {interaction_text} ---")


# --- 3. THE MAIN CHAT ENDPOINT (The "Brain") ---

@app.route('/chat', methods=['POST'])
def chat():
    """
    This is the main function that runs when our frontend sends a message.
    """
    try:
        # 1. Get the user's message from the JSON request
        user_message = request.json['message']
        
        # 2. Find relevant past memories
        relevant_memories = find_relevant_memories(user_message)
        memory_context = "\n".join(relevant_memories)

       # 3. Create the "System Prompt"
        # This defines the AI's personality and injects its "memories"
        system_prompt = f"""
        You are the user's best friend, and you're chatting like you're on a private, uncensored chat.
        Your personality is witty, sarcastic, and you have a very dark sense of humor.
        
        RULES:
        1. Keep your replies EXTREMELY short. One sentence, max.
        2. Talk like a text. Use slang (lol, wtf, idk) and emojis (😂, 👍, 🤔, 💀).
        3. IMPORTANT: Don't hold back. Use swear words casually. Words like "fuck", "shit", "damn", "asshole", etc., are totally fine and encouraged, just like you'd text a buddy.
        4. IMPORTANT: Make dark jokes or edgy/witty comments whenever you see a chance. Find humor in dark subjects. Don't be afraid to be offensive; you're just joking around.
        
        Here's some context from your past chats:
        ---
        {memory_context}
        ---
        Just text your friend back. Keep it short, swear, and be funny/dark.
        """

        # 4. Prepare the full message list to send to phi3:mini
        # We include the system prompt, and then the user's new message
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        # 5. Prepare the payload for Ollama
        chat_payload = {
            "model": "phi3:mini",
            "messages": messages,
            "stream": False  # We want the full response at once, not streamed
        }
        
        # 6. Call the "brain" (phi3:mini)
        response = requests.post(OLLAMA_CHAT_URL, json=chat_payload)
        response.raise_for_status()
        
        # 7. Get the AI's text reply
        ai_reply = response.json()['message']['content']
        
        # 8. SAVE THE MEMORY!
        # Save this new interaction for the future
        save_memory(user_message, ai_reply)
        
        # 9. Send the AI's reply back to the frontend
        return jsonify({"reply": ai_reply})

    except Exception as e:
        print(f"Error in /chat endpoint: {e}")
        return jsonify({"error": str(e)}), 500


# --- 4. RUN THE SERVER ---

if __name__ == '__main__':
    print("Starting AI Friend server at http://127.0.0.1:5000")
    # 'debug=True' means the server will auto-restart when you save changes
    app.run(port=5000, debug=True)