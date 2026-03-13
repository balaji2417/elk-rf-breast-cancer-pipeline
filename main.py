import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, confusion_matrix

logging.basicConfig(filename='cancer_rf_training.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)


logging.info("Starting Random Forest model training...")
logging.info(f"Number of training samples: {len(X_train)}")
logging.info(f"Number of testing samples: {len(X_test)}")


model.fit(X_train, y_train)
logging.info("Model training completed.")

predictions = model.predict(X_test)
score = model.score(X_test, y_test)
logging.info(f"Model accuracy on test data: {score:.4f}")


f1 = f1_score(y_test, predictions)
conf_matrix = confusion_matrix(y_test, predictions)


tn, fp, fn, tp = conf_matrix.ravel()

fp_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
fn_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

logging.info(f"F1 Score: {f1:.4f}")
logging.info(f"True Negative: {tn}")
logging.info(f"False Positive: {fp}")
logging.info(f"False Negative: {fn}")
logging.info(f"True Positive: {tp}")
logging.info(f"False Positive Rate: {fp_rate:.4f}")
logging.info(f"False Negative Rate: {fn_rate:.4f}")


logging.info(f"Model feature importances: {model.feature_importances_}")
logging.info(f"Number of estimators (trees): {model.n_estimators}")
logging.info("Pipeline execution finished.")