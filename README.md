# Iris Classification — Naive Bayes & SVM (Linear/RBF) 🌸

This project explores the classic **Iris** dataset using multiple classification algorithms:
- **Gaussian Naive Bayes**
- **Support Vector Classifier (SVC)** with **linear** and **rbf** kernels

The goal is to compare simple generative and margin-based classifiers on a small, well-structured dataset.

---

## 📂 Dataset
- **File:** `11-iris.csv`
- **Features:** `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`
- **Target:** `Species` (encoded as 0 = Setosa, 1 = Versicolor, 2 = Virginica)
- **Preprocessing:** Dropped `Id`, label-encoded `Species`, train/test split

---

## 🔎 Workflow
1. **EDA**
   - `head()`, `info()`, `describe()`, class distribution with `value_counts()`
   - Visualizations: `pairplot` and scatter plots (sepal/petal)
2. **Preprocessing**
   - Drop `Id`
   - Encode target (`LabelEncoder`)
   - `train_test_split`
3. **Modeling**
   - **GaussianNB**
   - **SVC(kernel="linear")**
   - **SVC(kernel="rbf")**
4. **Evaluation**
   - **Accuracy**
   - **Confusion Matrix**
   - **Classification Report** (precision / recall / f1)

---

## 📊 Results (Summary)
- **GaussianNB:** Baseline probabilistic classifier; performs competitively on Iris due to (approximately) Gaussian feature distributions within classes.
- **SVC (linear):** Strong when classes are close to linearly separable; simpler decision boundary, usually fast and stable.
- **SVC (rbf):** Captures non-linear boundaries; often yields the best accuracy on Iris by modeling the curved class fronts between **Versicolor** and **Virginica**.

> The notebook prints **accuracy**, **confusion matrices**, and **classification reports** for each model.  

---

## 🛠️ Tech Stack
- Python, NumPy, Pandas  
- Matplotlib, Seaborn  
- scikit-learn (`GaussianNB`, `SVC`, metrics)


---
