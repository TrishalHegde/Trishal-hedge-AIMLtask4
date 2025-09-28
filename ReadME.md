Data Loading & Inspection: The data.csv dataset is loaded using pandas, and an initial inspection is performed to check for missing values or inconsistencies.

Data Preprocessing:
Unnecessary columns (id, Unnamed: 32) are dropped.
The categorical diagnosis column is converted into a numerical format (M is mapped to 1, B to 0).

Data Splitting: The dataset is split into an 80% training set and a 20% testing set to allow for unbiased evaluation.![alt text](image.png)

Feature Scaling: All numerical features are scaled using StandardScaler. This ensures that features with larger ranges do not disproportionately influence the model.

Model Training: A Logistic Regression classifier is instantiated and trained on the scaled training data.

Model Evaluation: The trained model's performance is evaluated on the unseen test set using several key metrics:

Accuracy: The overall percentage of correct predictions.

Confusion Matrix: To visualize the breakdown of true positives, true negatives, false positives, and false negatives.![alt text](image-2.png)

Classification Report: To analyze precision, recall, and f1-score for each class (Benign and Malignant).![alt text](image-1.png)