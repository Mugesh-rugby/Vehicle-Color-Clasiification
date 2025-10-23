# 🚗 Vehicle Color Classification

## 📌 Overview

The **Vehicle Color Classification** project automatically identifies the color of vehicles from images using a **Random Forest classifier**.  
It extracts **HSV color histograms** as features and trains a model to predict vehicle colors.  
This can be used for **traffic monitoring, smart parking systems, vehicle detection**, and other automotive applications.

The dataset used is the [VCoR (Vehicle Color Recognition) Dataset](https://www.kaggle.com/datasets/landrykezebou/vcor-vehicle-color-recognition-dataset) from Kaggle.

---

## 🚀 Features

* 🎨 **Automatic Color Detection** – Classifies vehicles into multiple color categories.  
* 📊 **HSV Feature Extraction** – Uses Hue, Saturation, and Value histograms for better accuracy.  
* 🏋️ **Random Forest Classifier** – Efficient, interpretable, and fast to train.  
* 📈 **Evaluation Metrics** – Accuracy and classification reports on validation and test datasets.  
* 💾 **Model Saving** – Saves trained model and label encoder for future use.  

---

## 🛠 Tech Stack

* **Python** – Core programming and logic  
* **OpenCV** – Image preprocessing and feature extraction  
* **NumPy** – Data handling and numerical operations  
* **scikit-learn** – Random Forest classifier and evaluation  
* **Matplotlib** – Optional visualization of class distributions  
* **Joblib** – Model and label encoder serialization
 

---
## 📊 Workflow

* 🖼 **Input Images** → Resize to 224x224  
* 🎨 **Convert to HSV** → Hue, Saturation, Value color space  
* 📊 **Compute Histogram** → 3D HSV histogram → Flatten  
* 🏋️ **Random Forest Classifier** → Train & predict  
* 🎯 **Output** → Predicted vehicle color


## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Mugesh-rugby/vehicle-color-classification.git
cd vehicle-color-classification


## 📜 License

This project is licensed under the **MIT License**.  
You are free to use, modify, and distribute it with attribution.
