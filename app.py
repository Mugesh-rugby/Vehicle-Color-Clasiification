import os
import zipfile
from pathlib import Path
import traceback
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import matplotlib.pyplot as plt


IMG_SIZE = (224, 224)
MODEL_PATH = 'vehicle_color_model.joblib'


DATA_DIR = r'C:\Users\hp\Downloads\archive (1).zip'  


data_path = Path(DATA_DIR)
if data_path.suffix.lower() == '.zip':
    extract_dir = data_path.with_suffix('')  
    if not extract_dir.exists():
        print(f'Extracting {data_path} -> {extract_dir}')
        with zipfile.ZipFile(data_path, 'r') as z:
            z.extractall(extract_dir)
    DATA_DIR = str(extract_dir)
else:
    DATA_DIR = str(data_path)


def find_subdirs(root, names=('train', 'val', 'test')):
    found = {}
    for cur_root, dirs, files in os.walk(root):
        for d in dirs:
            if d.lower() in names and d.lower() not in found:
                found[d.lower()] = os.path.join(cur_root, d)
        if set(names).issubset(found.keys()):
            break
    return found

found = find_subdirs(DATA_DIR)
TRAIN_DIR = found.get('train', os.path.join(DATA_DIR, 'train'))
VAL_DIR = found.get('val', os.path.join(DATA_DIR, 'val'))
TEST_DIR = found.get('test', os.path.join(DATA_DIR, 'test'))

missing = [p for p in (TRAIN_DIR, VAL_DIR, TEST_DIR) if not os.path.isdir(p)]
if missing:
    top_entries = os.listdir(DATA_DIR) if os.path.isdir(DATA_DIR) else []
    raise FileNotFoundError(
        f"Required directory(s) not found: {missing}\n"
        f"Top-level entries in DATA_DIR ({DATA_DIR}): {top_entries}\n"
        "Provide the correct DATA_DIR or restructure your dataset."
    )

def extract_color_hist(image, bins=(8, 8, 8)):
 
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def load_dataset(directory, img_size=IMG_SIZE):
    X = []
    y = []
    for class_name in sorted(os.listdir(directory)):
        class_dir = os.path.join(directory, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                continue
            path = os.path.join(class_dir, fname)
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            feat = extract_color_hist(img)
            X.append(feat)
            y.append(class_name)
    return np.array(X), np.array(y)

try:
    X_train, y_train = load_dataset(TRAIN_DIR)
    X_val, y_val = load_dataset(VAL_DIR)
    X_test, y_test = load_dataset(TEST_DIR)
except Exception:
    print("Error loading datasets. Traceback:")
    traceback.print_exc()
    raise

print(f"Samples -> train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}")

if len(y_train) == 0:
    raise ValueError("No training samples found. Check TRAIN_DIR contents.")

# Encode labels
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_val_enc = le.transform(y_val) if len(y_val) else np.array([])
y_test_enc = le.transform(y_test) if len(y_test) else np.array([])

# Train classifier
clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
print("Training RandomForest...")
clf.fit(X_train, y_train_enc)

# Save model and label encoder
joblib.dump({'model': clf, 'label_encoder': le}, MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")

# Evaluate
y_val_pred = clf.predict(X_val) if len(X_val) else np.array([])
y_test_pred = clf.predict(X_test) if len(X_test) else np.array([])

if len(y_val_pred):
    val_acc = accuracy_score(y_val_enc, y_val_pred)
    print(f"Validation Accuracy: {val_acc:.4f}")
    print("Validation classification report:")
    print(classification_report(y_val_enc, y_val_pred, target_names=le.classes_))

if len(y_test_pred):
    test_acc = accuracy_score(y_test_enc, y_test_pred)
    print(f"Test Accuracy: {test_acc:.4f}")
    print("Test classification report:")
    print(classification_report(y_test_enc, y_test_pred, target_names=le.classes_))


try:
    import collections
    counts = collections.Counter(y_train)
    labels, values = zip(*sorted(counts.items()))
    plt.figure(figsize=(8,4))
    plt.bar(labels, values)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.title('Training samples per class')
    plt.show()
except Exception:
    print("Could not plot class distribution (no display?).")


print("Finished training and evaluation. Model saved to:", MODEL_PATH)


if 'val_acc' in locals():
    print(f'Validation Accuracy: {val_acc:.2f}')
if 'test_acc' in locals():
    print(f'Test Accuracy: {test_acc:.2f}')


