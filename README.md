# 🤖 AI-Friend: Contextual Chatbot

**AI-Friend** is an Artificial Intelligence project designed to function as an **AI Contextual Chatbot**. It uses deep learning and Natural Language Processing (NLP) techniques to understand and respond to user queries, primarily focusing on domain-specific support, such as for a cybersecurity industry.

## 💻 Tech Stack & Dependencies

| Component | Technology / Concept | Libraries (Likely Used) |
| :--- | :--- | :--- |
| **Language** | Python | N/A |
| **Core AI** | Neural Networks, Deep Learning | `tensorflow`, `tflearn` |
| **NLP** | Natural Language Processing (NLP) | `nltk` |
| **Data / Utils** | JSON | `numpy`, `random`, `json` |

---

## ✨ Core Features & Concepts

| Module | Description | Implementation Detail |
| :--- | :--- | :--- |
| **Contextual Conversation** | The chatbot maintains conversational flow and context for relevant follow-up responses. | Utilizes Neural Networks trained on user-defined intents. |
| **Intent Recognition** | Processes user input to categorize the query into a known intent (e.g., "Ask about services," "Define term"). | Training data sourced from the `intents.json` file. |
| **Cybersecurity Focus** | Provides instant service and information retrieval for common questions in a specialized domain. | Designed to answer questions like, "What is cryptography?" or "Which services do you provide?". |

---

## 🚀 Getting Started

### Prerequisites

You need **Python 3** installed, along with the required machine learning and NLP libraries.

1.  **Install Dependencies:**
    ```bash
    pip install nltk
    pip install tensorflow==1.13.2
    pip install numpy
    pip install tflearn
    # Note: tflearn often requires a specific older version of TensorFlow (1.x).
    ```
2.  **Download Training Data:**
    Ensure the `intents.json` file is present in your project directory. This file contains the patterns and responses used for training the model.

### How to Run

The core application logic is typically contained within a Jupyter Notebook (`Chatbot.ipynb`) or a set of Python scripts.

1.  **Use Jupyter Notebook:**
    * Open `Chatbot.ipynb` with Jupyter Notebook.
    * Run each cell sequentially to load, train, and initialize the model.

2.  **Interact with the Chatbot (After running all cells):**
    Call the primary response function with your query:
    ```python
    response("What is the location of your company?")
    # or
    response("What is Hashing?")
    ```

***

To explore more ideas and techniques relevant to building this type of application, watch this guide: [5 Unique Python AI Project Ideas & HOW To Build Them](https://www.youtube.com/watch?v=HIvQWdqvl7o).
