# 🎬 RNN Movie Review Sentiment Classification

A Deep Learning based Sentiment Analysis project that classifies IMDb movie reviews as **Positive 😊** or **Negative 😞** using a **Recurrent Neural Network (RNN)** model built with TensorFlow/Keras and deployed with Streamlit.

This project demonstrates how Natural Language Processing (NLP) and Deep Learning can be combined to understand human emotions from text data. The model is trained on the IMDb movie review dataset and predicts sentiment from user-entered reviews in real time.

---

# 🚀 Features

- ✅ Movie Review Sentiment Prediction
- ✅ Real-time Text Classification
- ✅ Deep Learning using SimpleRNN
- ✅ Interactive Streamlit UI
- ✅ IMDb Dataset Integration
- ✅ TensorFlow/Keras Based Model

---

# 🧠 Project Workflow

1. Load IMDb Dataset
2. Preprocess & Tokenize Text
3. Apply Sequence Padding
4. Train RNN Model
5. Save Trained Model
6. Build Streamlit Frontend
7. Predict Sentiment from User Input

---

# 🛠️ Tech Stack

| Technology | Usage |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning Framework |
| NumPy | Numerical Computation |
| Streamlit | Web Application UI |
| IMDb Dataset | Sentiment Analysis Dataset |

---

# 📂 Project Structure

```bash
RNN-Classification-Moview-Review/
│
├── main.py                     # Streamlit App
├── simplernn.ipynb             # Model Training Notebook
├── prediction.ipynb            # Prediction Testing
├── simple_rnn_imdb.h5          # Trained Model
├── requirements.txt            # Required Dependencies
├── README.md                   # Project Documentation
└── assets/                     # Images/Screenshots (optional)
```

---

# 📊 Model Architecture

The project uses a **Simple Recurrent Neural Network (SimpleRNN)** architecture:

- Embedding Layer
- SimpleRNN Layer
- Dense Output Layer
- Sigmoid Activation

The model performs binary classification:

- **1 → Positive Review**
- **0 → Negative Review**

---

# 📦 Installation & Setup

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/RohitRothore/RNN-Classification-Moview-Review.git
```

## 2️⃣ Navigate to Project Folder

```bash
cd RNN-Classification-Moview-Review
```

## 3️⃣ Create Virtual Environment (Optional)

```bash
conda create -p venv python=3.11 -y
```

## 4️⃣ Activate Environment

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

## 5️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
streamlit run main.py
```

After running, open the local URL shown in the terminal:

```bash
http://localhost:8501
```

---

# 📝 Example Reviews

## ✅ Positive Review

```text
This movie was absolutely fantastic. The acting and storyline were amazing.
```

## ❌ Negative Review

```text
Worst movie ever. Completely boring and waste of time.
```

---

# 📈 Dataset Information

The project uses the **IMDb Movie Review Dataset** containing:

- 50,000 Movie Reviews
- Binary Sentiment Labels
- Balanced Positive & Negative Samples

Dataset provided by TensorFlow/Keras.

---

# 🖥️ UI Preview

Add screenshots of your Streamlit app here.

```md
![App Screenshot](assets/screenshot.png)
```

---

# 🔥 Future Improvements

- ✅ Add LSTM & GRU Models
- ✅ Deploy on Streamlit Cloud
- ✅ Add Attention Mechanism
- ✅ Improve Accuracy
- ✅ Add Multi-class Sentiment Analysis
- ✅ Docker Deployment

---

# 📚 Learning Concepts Covered

- Natural Language Processing (NLP)
- Tokenization
- Word Embedding
- Sequence Padding
- RNN Architecture
- Binary Classification
- Deep Learning Deployment

---

# 🤝 Contributing

Contributions are welcome!

If you'd like to improve this project:

1. Fork the Repository
2. Create a New Branch
3. Commit Changes
4. Push to GitHub
5. Create Pull Request

---

# 👨‍💻 Author

## Rohit Rathore

- GitHub: https://github.com/RohitRothore
- LinkedIn: Add your LinkedIn profile here

---

# ⭐ Support

If you liked this project:

- 🌟 Star the Repository
- 🍴 Fork the Project
- 🧠 Share with Others

---

# 📜 License

This project is licensed under the MIT License.

---

# 📌 References

- TensorFlow/Keras Documentation
- Streamlit Documentation
- IMDb Dataset Documentation
