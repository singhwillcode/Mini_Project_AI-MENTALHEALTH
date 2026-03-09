# 🎓 MindMate AI — Technical Viva Q&A Guide

This document contains a comprehensive list of technical questions and answers that an examiner might ask during a project viva. It covers the deep learning model, NLP techniques, and system architecture.

---

## 🧠 Section 1: Deep Learning & Model Architecture

### Q1: What machine learning model is used in MindMate?

**A:** The project uses a **Bidirectional Long Short-Term Memory (Bi-LSTM)** network, enhanced with a custom **Attention Mechanism**. This deep learning model is built using TensorFlow and Keras.

### Q2: Why did you choose a Bi-LSTM over a standard RNN or LSTM?

**A:**

- A standard RNN suffers from the "vanishing gradient problem" and forgets earlier words in a long sentence.
- A standard LSTM solves the forgetting problem but only reads text in one direction (left-to-right).
- A **Bi-LSTM** reads the sentence in *both* directions (left-to-right and right-to-left). This is crucial for understanding context. For example, in the sentence "I am not feeling happy today," reading backward helps the model connect "happy" to "not" immediately, preventing it from misclassifying the text as positive.

### Q3: What is the purpose of the "Attention Mechanism" in your model?

**A:** Not all words in a sentence carry the same emotional weight. In the sentence "Kal mera exam hai aur mujhe bohot darr lag raha hai," the words "darr" (scared) and "exam" are much more important than "mera" or "hai."
The Attention Layer assigns mathematical weights (probabilities) to each word, allowing the model to focus heavily on the most important sentiment-bearing words before making a prediction.

### Q4: Explain your model's neural network structure layer by layer

**A:**

1. **Embedding Layer:** Converts words (integers) into dense, meaningful math vectors (100 dimensions).
2. **SpatialDropout1D (0.2):** Randomly drops 20% of the 1D feature maps to prevent overfitting.
3. **Bidirectional LSTM (128 units):** Reads the sequence forwards and backwards, outputting a sequence of vectors.
4. **Attention Layer (Custom):** Weighs the LSTM outputs to focus on key words.
5. **Dense (64 units, ReLU):** A hidden layer to learn complex non-linear combinations.
6. **Dropout (0.3):** Drops 30% of neurons to further prevent overfitting.
7. **Dense (5 units, Softmax):** The final output layer. It uses Softmax to output a probability distribution across the 5 classes (Happy, Sad, Critical, Out_of_Context, Chitchat).

---

## ⚙️ Section 2: Model Training Parameters

### Q5: What is an Epoch? How many epochs did you train the model for?

**A:** An epoch represents ONE complete pass of the entire training dataset through the neural network.
In our project script (`train_model.py`), the model is trained for **15 epochs**. However, we use an **EarlyStopping** callback to stop training early if the model stops improving, saving time and preventing overfitting.

### Q6: What is the Batch Size in your project?

**A:** Our batch size is **32**. This means the model processes 32 sentences at a time, calculates the error, and updates its weights. A batch size of 32 provides a good balance between training stability and memory efficiency.

### Q7: Which Optimizer and Loss Function did you use?

**A:**

- **Optimizer:** `Adam`. It automatically adjusts the learning rate during training and is highly efficient for NLP tasks.
- **Loss Function:** `sparse_categorical_crossentropy`. We use "categorical" because we have more than two classes (5 classes). We use "sparse" because our labels are integers (0, 1, 2, 3, 4) rather than one-hot encoded arrays.

---

## 📝 Section 3: Natural Language Processing (NLP)

### Q8: How does the model understand Hinglish text?

**A:** Neural networks only understand numbers, not text. We use the **Keras Tokenizer** to create a dictionary of all words in our dataset.

- Top `VOCAB_SIZE` (10,000) words are kept.
- Each word is assigned an integer index (e.g., "sad" = 4, "darr" = 12).
- The text is converted into a sequence of numbers before entering the model.

### Q9: What is Padding and why is it necessary?

**A:** Neural networks require all input arrays to have the exact same shape. However, user input varies in length (e.g., "hi" vs. "I am feeling very bad today because of exams").
We defined a `MAX_LENGTH` of 20 words.

- If a sentence has 5 words, we "pad" it with 15 zeros at the end (`padding='post'`).
- If a sentence has 30 words, we truncate it to 20 words (`truncating='post'`).

### Q10: How did you handle data imbalance or lack of diversity in the dataset?

**A:** We wrote an augmentation script (`augment_dataset.py`) that performs:

1. **Synonym Replacement:** Randomly swaps words with their Hinglish synonyms (e.g., replacing "sad" with "udas" or "akela" with "lonely").
2. **Noise Injection:** Simulates Gen-Z typing habits (e.g., "sad" -> "saddd") to make the model robust against typos.
3. This expanded our dataset to over 6,000 rows.

---

## 🔄 Section 4: System Architecture & Groq API

### Q11: If you already have a Bi-LSTM model, why do you need the Groq API?

**A:** We use a **Hybrid Architecture**.

- **The Bi-LSTM Model** acts as the clinical safety net. It safely and predictably classifies the emotion and risk level. LLMs are prone to hallucination; we cannot trust an API to decide if a user is suicidal.
- **The Groq API (Llama 3.3 70B)** acts as the **Response Enhancer**. If our bot just read from a JSON file, it would repeat the same 5 sentences endlessly and sound robotic.
Once the Bi-LSTM decides what advice to give, we pass the static response to Groq to instantly **rephrase it dynamically**. This guarantees clinical safety (the core meaning is hardcoded) but provides infinite conversational variety.

### Q12: How does your Risk Analysis Engine work?

**A:** The engine combines three factors to determine the true risk (NORMAL, MODERATE, HIGH, CRITICAL):

1. **Model Prediction:** What class did it predict? (Critical = 2, Sad = 1).
2. **Confidence Score:** If the model predicts "Critical" but confidence is only 30%, it might be a false positive.
3. **Keyword Overrides:** If confidence is low, the bot checks against an explicit list of dangerous words.
*Example Rule:* If emotion is `Sad`, but `Confidence > 80%`, the Risk is upgraded from LOW to MODERATE.

### Q13: Why did you switch from Gemini to Groq?

**A:** Groq utilizes an LPU (Language Processing Unit) architecture rather than traditional GPUs, which allows Llama models to run at incredibly high speeds (often 300+ tokens per second).
Because we use the API to dynamically rewrite every response mid-conversation, we needed millisecond latency so the user doesn't experience lag. Gemini was too slow for real-time chatbot rephrasing.

### Q14: How does the bot remember past context?

**A:** The bot uses a **sliding window memory queue**. It stores the last 5 conversational turns (User message + Bot response) in a dictionary. When the Groq LLM fallback is triggered, this history is injected into the prompt so the LLM knows what was just discussed.

---

## 🚀 Section 5: Future Scope / Real World Deployment

### Q15: What are the limitations of your current system?

**A:**

1. **API Dependency:** The dynamic conversation relies on an internet connection to the Groq API. Without it, the bot falls back to static, repetitive JSON responses.
2. **Vocabulary Limits:** The Tokenizer only knows 10,000 words. Completely new slang might not be recognized well by the Bi-LSTM.
3. **Hardcoded State:** Currently, conversational memory resets when the Python script stops. There is no database (like MongoDB or PostgreSQL) attached to save user profiles long-term.

### Q16: How would you deploy this project for real users?

**A:**

1. **Backend:** Wrap the `test_bot.py` logic in a **FastAPI** or **Flask** REST API application.
2. **Frontend:** Build a React.js or Flutter app for the chat interface.
3. **Database:** Use MongoDB to store user sessions safely and securely.
4. **Hosting:** Deploy the API to AWS, Render, or Heroku, and protect the Groq API key using environment variables (`.env`).
