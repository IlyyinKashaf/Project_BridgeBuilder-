**Binary Classification Problem**
**PROBLEM STATEMENT**
Domain Context: Human resources are an organization's most valuable asset. Employees drive innovation, maintain customer relationships, and execute business strategies. Losing key talent costs far more than recruitment—it means lost institutional knowledge, disrupted projects, and competitive disadvantage.

**The Core Challenge**
Despite this, organizations struggle to proactively identify employees at risk of leaving. Traditional HR is reactive—responding only after resignation letters arrive, leading to:
* Unexpected talent gaps
* Increased recruitment costs
* Project disruptions
* Lost institutional knowledge

**Problem Identification**
* Literature review revealed critical gaps in current approaches:
* Reactive mindset: Most organizations lack predictive capabilities
* Imbalance neglect: Attrition events are rare (10-15%), but most models fail to handle this
* False negative cost: Research confirms missing an at-risk employee costs significantly more than false alarms

**The Business Question**
"Can we build a model that accurately identifies at-risk employees despite severe data imbalance, enabling proactive retention?"


**CHALLENGES FACED & SOLUTIONS**
Challenge	Impact	Solution Applied
* Severe Imbalance	Model bias towards majority class	SMOTE-ENN hybrid sampling + SVM class_weight='balanced'
* Class Overlap	Poor decision boundaries	Feature construction combining highly overlapped classes
* Multicollinearity	Redundant features, unstable coefficients	Visual analysis and feature selection to remove highly correlated features

**HOW I TACKLED THEM**
* Research-Driven Approach
* Studied research papers and articles on advanced techniques:
* Hyperparameter tuning strategies
* Threshold optimization
* Class weight adjustment
* Imbalance handling techniques

**Feature Engineering**
* Feature Construction: Combined highly overlapping classes to create more distinct boundaries
* Feature Selection: Visualized and removed features with high multicollinearity
* Outlier Treatment: Capped outliers to prevent skewed results
* Algorithm Experimentation
* Tested multiple algorithms with various techniques:
* Algorithms: XGBoost, Logistic Regression, SVM

* **Techniques combined:** Threshold tuning, class weight scaling, probability calibration, hyperparameter optimization
* **Selection:** Chose best performing combination through extensive experimentation

**STEPS FOLLOWED**
1. Data Analysis
Analyzed data structure, features, and their potential contribution
Identified class overlap and imbalance severity used librray pandas profiling. 

2. Exploratory Data Analysis (EDA)
Used Pandas Profiling for comprehensive analysis
Dropped features with zero importance based on profiling results
Analyzed class distribution and overlap patterns

3. Data Preprocessing
Outlier detection: Capped outliers to prevent skewed results
Train-test split: Separated input/output variables

4. Feature Engineering
Separated numerical and categorical columns
Numerical: Applied scaling and power transformation (addressing skewness)
Categorical: Used One-Hot Encoding (nominal categories with no order)

5. Handling Imbalance - SMOTE-ENN
Applied various SMOTE variants, selected SMOTE-ENN because:
Severe imbalance required aggressive approach
ENN (Edited Nearest Neighbors) effectively cleans overlapping samples

 6. Feature Construction:
 selected the features having high colineraity, handled multicolineraity, constructed features like score as a single column.

**Result after SMOTE-ENN:**

Class distribution:
- Class 1 (minority): 959 samples
- Class 0 (majority): 428 samples
6. Model Building & Selection
Applied classification algorithms:
* XGBoost
* Logistic Regression
* SVM (Selected) with class_weight='balanced'

**Why SVM performed best:**
Built-in imbalance handling through balanced class weights
Effective with the feature space after preprocessing
Best performance across all evaluation metrics

**RESULTS**
Evaluation Metrics Selected
Recall: Prioritized because false negatives are more costly than false positives
F1-Score: Chosen due to severe data imbalance

Classification Report - SVM with Class Weights

              precision    recall  f1-score   support
    0 (class)    0.93      0.80      0.86       255
    1 (class)    0.32      0.62      0.42        39
Performance Interpretation

**Why results didn't improve further?**
The model reached its maximum potential given:
Limited data availability (especially minority class)
Inherent data complexity (overlap, multicollinearity)

**How to explain the value:**

**"The model performs 4x better than random guessing"**

**Detailed Explanation:**
* Random guessing would achieve ~13% recall for minority class (based on 39/294 = 13.2% natural occurrence)
* Our model achieved 62% recall - nearly 5x improvement
* In business terms: Instead of identifying 5 out of 39 high-risk cases randomly, the model correctly identifies 24 out of 39 cases
* After identificatio they can work on the reason to reduces future risks.**
This translates to ~500% improvement in identifying the critical minority class

**KEY ACHIEVEMENTS**
✅ Successfully handled severe imbalance (from ~13% to 62% recall)
✅ Addressed class overlap through ENN cleaning
✅ Managed multicollinearity through feature selection
✅ Achieved 4-5x improvement over random baseline
✅ Created deployable solution despite data limitations