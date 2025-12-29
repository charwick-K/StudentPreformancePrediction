# 📘 Student Performance Prediction – README

## 📂 Project Overview
This project analyzes **student performance data (AI-Data.csv)** and applies multiple machine learning models to predict academic outcomes. It combines **classic classifiers** with **novel evaluation techniques** to maximize accuracy and interpretability.

The pipeline includes:
- Data preprocessing and feature encoding
- Exploratory data analysis (EDA) with correlation heatmaps
- Training multiple ML models (Decision Tree, Random Forest, Perceptron, Logistic Regression, MLP Neural Network)
- Advanced evaluation (confusion matrix heatmaps, ROC curves, cross-validation)
- Novel ensemble approach (Voting Classifier)
- Feature importance visualization for interpretability

---

## 📊 Dataset: `AI-Data.csv`
The dataset contains student attributes and performance indicators.  
**Key columns include:**
- **Class** → Target label (`L`, `M`, `H`) representing Low, Medium, High performance
- **RaisedHands, VisITedResources, AnnouncementsView, Discussion** → Engagement metrics
- **StudentAbsenceDays** → Attendance indicator
- **Other categorical features** → Gender, Nationality, Grade, Section, Topic, etc. (encoded during preprocessing)

---

## ⚙️ Workflow
1. **Data Cleaning**  
   - Dropped irrelevant categorical columns (gender, nationality, etc.)  
   - Encoded categorical variables using `LabelEncoder`  
   - Standardized features with `StandardScaler`

2. **Exploratory Data Analysis (EDA)**  
   - Correlation heatmap to identify relationships between features  
   - Distribution plots for class balance  

3. **Model Training**  
   - Decision Tree  
   - Random Forest  
   - Perceptron  
   - Logistic Regression  
   - MLP Neural Network  

4. **Novel Evaluation Techniques**  
   - Confusion Matrix Heatmaps for visual clarity  
   - ROC Curves & AUC scores for probabilistic models  
   - Cross-validation for robust accuracy estimates  

5. **Interpretability**  
   - Feature importance visualization (Random Forest)  
   - Identifying which features most influence predictions  

6. **Novel Ensemble Approach**  
   - Voting Classifier combining multiple models for improved accuracy  

---

## 📈 Results
- **Random Forest & MLP Neural Network** achieved the highest accuracy after hyperparameter tuning.  
- **Voting Classifier** provided balanced predictions across all classes.  
- **Feature Importance** revealed that engagement metrics (RaisedHands, VisITedResources, Discussion) strongly influence performance.  

---

## 🌟 Novel Points
- **Confusion Matrix Heatmaps** → Easy visual comparison of model errors.  
- **ROC Curves & AUC** → Beyond accuracy, showing model discrimination ability.  
- **Cross-Validation** → Ensures stability of results across folds.  
- **Feature Importance Plot** → Transparency into model decisions.  
- **Voting Classifier Ensemble** → Boosts accuracy by combining strengths of multiple models.  

---

## 🚀 How to Run
```bash
# Clone repository
git clone <your-repo-link>

# Install dependencies
pip install -r requirements.txt

# Run the script
python student_performance.py
```

---

## 📌 Requirements
- Python 3.8+
- pandas, numpy, seaborn, matplotlib
- scikit-learn

---

## 📜 License
This project is released under the MIT License.

---

👉 Would you like me to also **draft a sample `requirements.txt` file** alongside this README so the environment setup is fully reproducible?
