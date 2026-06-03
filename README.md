# Fake News Detection with TensorFlow

A beginner-friendly Natural Language Processing project for classifying news articles as **Fake** or **Real** using TensorFlow and Keras.

This project is implemented as a Jupyter Notebook and was created mainly for educational and portfolio purposes.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Model Architecture](#model-architecture)
- [Technologies Used](#technologies-used)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Training](#training)
- [Educational Purpose](#educational-purpose)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

Fake news detection is a common text classification task in Natural Language Processing.

In this project, a neural network model is trained to classify news articles into two categories:

- `Fake News`
- `Real News`

The model uses multiple input features from each news article:

- News title
- Full news text
- News subject/category

The final output of the model is a binary prediction:

| Label | Meaning |
|---|---|
| `1` | Fake News |
| `0` | Real News |

---

## Dataset

The dataset used in this project is the **Fake and Real News Dataset** from Kaggle.

Dataset link:

[Fake and Real News Dataset on Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

The dataset contains two main CSV files:

| File | Description |
|---|---|
| `Fake.csv` | Contains fake news articles |
| `True.csv` | Contains real news articles |

Each file includes the following columns:

| Column | Description |
|---|---|
| `title` | Title/headline of the news article |
| `text` | Full text of the news article |
| `subject` | News category or subject |
| `date` | Publication date |

During preprocessing, a new column named `is_fake` is added:

| Source File | `is_fake` Value |
|---|---|
| `Fake.csv` | `1` |
| `True.csv` | `0` |

After that, both datasets are merged into a single dataset named:

```text
news_dataset.csv
```

---

## Project Workflow

The project follows these main steps:

1. Download the dataset using `kagglehub`
2. Load fake and real news CSV files with Pandas
3. Add binary labels to both datasets
4. Combine fake and real news data into one dataset
5. Save the merged dataset as a CSV file
6. Load the dataset using TensorFlow `tf.data`
7. Remove unused columns such as `date`
8. Split the data into training, validation, and test sets
9. Adapt text preprocessing layers on training data
10. Build a multi-input neural network model
11. Train the model
12. Evaluate model performance

---

## Model Architecture

This project uses a multi-input neural network model with three input branches.

### Title Input Branch

The title column is processed using a text vectorization layer and an embedding layer.

```text
Title Input
→ TextVectorization
→ Embedding
→ GlobalAveragePooling1D
```

### Text Input Branch

The full article text is processed separately with its own vectorization and embedding layers.

```text
Text Input
→ TextVectorization
→ Embedding
→ GlobalAveragePooling1D
```

### Subject Input Branch

The subject/category column is processed using a string lookup layer and an embedding layer.

```text
Subject Input
→ StringLookup
→ Embedding
→ GlobalAveragePooling1D
```

### Final Classification Layers

The outputs of all three branches are concatenated and passed through dense layers.

```text
Concatenate
→ Dense
→ Dropout
→ Dense
→ Sigmoid Output
```

The final layer uses a sigmoid activation function because this is a binary classification problem.

---

## Technologies Used

The main tools and libraries used in this project are:

- Python
- NumPy
- Pandas
- Matplotlib
- TensorFlow
- Keras
- KaggleHub
- Jupyter Notebook

---

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/Amirhosseinesbati/FakeNewsNet-TF.git
cd FakeNewsNet-TF
```

### 2. Install Required Libraries

```bash
pip install numpy pandas matplotlib tensorflow kagglehub pydot notebook
```

### 3. Open Jupyter Notebook

```bash
jupyter notebook
```

Then open the notebook file and run the cells step by step.

---

## Project Structure

This project is notebook-based and has a simple structure.

```text
FakeNewsNet-TF/
│
├── fake_and_real_news_Detection.ipynb
├── README.md
└── archive/
    └── dataset files
```

The dataset files are downloaded automatically using `kagglehub`.

> Note: It is recommended not to upload large dataset files to GitHub.  
> You can add the dataset folder to `.gitignore`.

Example `.gitignore`:

```text
archive/
*.csv
```

---

## Training

The model is compiled using the Adam optimizer and binary cross-entropy loss.

```python
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

The model is trained using:

```python
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)
```

The dataset is split into:

| Dataset Split | Purpose |
|---|---|
| Training set | Used to train the model |
| Validation set | Used to monitor performance during training |
| Test set | Used for final evaluation |

---

## Educational Purpose

This project was created mainly for learning and portfolio purposes.

The goal of this notebook is to demonstrate:

- How to work with a real-world text dataset
- How to build a TensorFlow data pipeline
- How to use `TextVectorization` for NLP preprocessing
- How to create a neural network with multiple text inputs
- How to train a binary classification model
- How to structure a machine learning notebook for a portfolio

This project is not intended to be used as a production-ready fake news detection system.

---

## Limitations

Although the model can learn patterns from the dataset, it has some limitations:

- The dataset may contain source-specific patterns.
- The model may not generalize well to real-world news from new sources.
- No advanced language model such as BERT or RoBERTa is used.
- The project does not include detailed explainability analysis.
- The focus is on learning and implementation, not production deployment.

---

## Future Improvements

Possible improvements for future versions:

- Add precision, recall, F1-score, and confusion matrix
- Evaluate the model on the test dataset
- Save and reload the trained model
- Add a function for predicting custom news articles
- Use more advanced NLP models such as BERT or DistilBERT
- Add text cleaning and normalization
- Create a simple web app using Streamlit or FastAPI
- Deploy the model as an API
- Compare different model architectures

---

## Important Note

This notebook is designed as an educational machine learning project.

For real-world fake news detection, a much more robust system is required, including:

- Larger and more diverse datasets
- Careful bias analysis
- Model explainability
- Continuous evaluation
- Monitoring after deployment
- Human fact-checking support

---

## Author

Developed by **AmirhosseinEsbati**

GitHub: [https://github.com/Amirhosseinesbati](https://github.com/Amirhosseinesbati)

---

## License

This project is created for educational purposes.

Please check the original Kaggle dataset page for dataset license and usage terms.