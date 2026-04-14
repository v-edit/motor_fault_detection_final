import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# PATH SETUP
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'feature_dataset.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'data', 'models')


class ModelTrainer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

        self.models = {
            'SVM': SVC(kernel='rbf'),
            'Random Forest': RandomForestClassifier(n_estimators=100),
            'KNN': KNeighborsClassifier(n_neighbors=3)
        }

        self.best_model = None
        self.best_model_name = None

        os.makedirs(MODEL_DIR, exist_ok=True)

    # -------------------------------
    # LOAD DATA (FULLY SAFE)
    # -------------------------------
    def load_data(self):
        print("Loading dataset from:", DATASET_PATH)

        if not os.path.exists(DATASET_PATH):
            raise FileNotFoundError("Run build_dataset.py first")

        df = pd.read_csv(DATASET_PATH)

        if df.empty:
            raise ValueError("Dataset is empty")

        print("Dataset size:", len(df))

        X = df.drop('label', axis=1)
        y = df['label']

        y_encoded = self.label_encoder.fit_transform(y)

        class_counts = pd.Series(y_encoded).value_counts()
        print("\nClass distribution:\n", class_counts)

        if len(class_counts) < 2:
            raise ValueError("Need at least 2 classes")

        # SAFE stratify
        if class_counts.min() < 2:
            stratify = None
        else:
            stratify = y_encoded

        # SAFE test size
        test_size = 0.2 if len(df) >= 10 else 0.5

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=test_size,
            random_state=42,
            stratify=stratify
        )

        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        return X_train, X_test, y_train, y_test

    # -------------------------------
    # SAFE CROSS VALIDATION
    # -------------------------------
    def safe_cv(self, model, X_train, y_train):
        n_samples = len(X_train)
        class_counts = pd.Series(y_train).value_counts()

        min_class_samples = class_counts.min()

        # CV folds must be <= smallest class size
        max_possible_cv = min(n_samples, min_class_samples)

        if max_possible_cv < 2:
            print("Skipping cross-validation (too little data)")
            return np.array([0])

        cv_splits = min(3, max_possible_cv)

        try:
            return cross_val_score(model, X_train, y_train, cv=cv_splits)
        except:
            print("Skipping cross-validation (error avoided)")
            return np.array([0])

    # -------------------------------
    # TRAIN
    # -------------------------------
    def train_all_models(self):
        X_train, X_test, y_train, y_test = self.load_data()

        results = {}

        for name, model in self.models.items():
            print(f"\n{'='*50}")
            print(f"Training {name}")
            print(f"{'='*50}")

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)

            cv_scores = self.safe_cv(model, X_train, y_train)

            print(f"Accuracy: {accuracy:.4f}")
            print(f"CV Score: {cv_scores.mean():.4f}")

            print("\nClassification Report:")
            print(classification_report(
                y_test, y_pred,
                target_names=self.label_encoder.classes_
            ))

            # SAFE confusion matrix
            try:
                cm = confusion_matrix(y_test, y_pred)

                plt.figure()
                sns.heatmap(cm, annot=True, fmt='d',
                            xticklabels=self.label_encoder.classes_,
                            yticklabels=self.label_encoder.classes_)

                plt.title(name)
                plt.savefig(os.path.join(MODEL_DIR, f"{name}.png"))
                plt.close()

            except:
                print("Skipping confusion matrix")

            results[name] = {
                'model': model,
                'accuracy': accuracy
            }

        # Best model
        self.best_model_name = max(results, key=lambda x: results[x]['accuracy'])
        self.best_model = results[self.best_model_name]['model']

        print("\nBEST MODEL:", self.best_model_name)

        return results

    # -------------------------------
    # SAVE
    # -------------------------------
    def save_model(self):
        path = os.path.join(MODEL_DIR, 'best_model.pkl')

        joblib.dump({
            'model': self.best_model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder
        }, path)

        print("Model saved at:", path)


# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_all_models()
    trainer.save_model()