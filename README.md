

# Pneumonia Detection using CNN

This project implements a **Convolutional Neural Network (CNN)** model for automatic **pneumonia detection from chest X-ray images**.  
The model is trained on a dataset split into **train / validation / test** sets and uses **threshold tuning** to improve **recall**, reducing false negatives in pneumonia detection.

---

##  Project Structure

```

PNEUMONIA_DETECTION
├── data                        
│   ├── train
│   │      ├── NORMAL
│   │      └── PNEUMONIA
│   ├── test
│   │      ├── NORMAL
│   │      └── PNEUMONIA
│   └── val
│         ├── NORMAL
│         └── PNEUMONIA
│
├── models
│   └── pneumonia_detection_model.h5   
│
├── notebooks
│   └── analysis.ipynb           
│
├── plots                  
│   ├── confusion_matrix.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
│
├── reports
│   └── evaluation_report.txt   summary
│
├── research
│   └── research.pdf             
│
├── scr                     
│   ├── app.py                  
│   ├── directions.py          
│   ├── metrics.py              
│   ├── model.py                 
│   └── preprocessing.py       
│
├── venv
│
├── requirements.txt
│   
└── README.md                     

````

---

##  Methods

- **Dataset**: Chest X-ray images labeled as **Normal** or **Pneumonia**  
- **Preprocessing**: Image rescaling, normalization, and augmentation  
- **Model**: CNN with **sigmoid** binary classification output  
- **Training**: Binary cross-entropy loss, optimizer Adam, class weighting  
- **Threshold Tuning**: Adjusted decision threshold to maximize **Recall**  

Mathematical formulation:

- **Sigmoid Output:**
$$
\hat{y} = \sigma(Wx + b) = \frac{1}{1 + e^{-(Wx+b)}}
$$

- **Binary Cross-Entropy Loss:**
$$
L = -\frac{1}{N} \sum_{i=1}^N \big[ y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i) \big]
$$

---

##  Results

- **Confusion Matrix** → `plots/confusion_matrix.png`  
- **ROC Curve** → `plots/roc_curve.png`  
- **Precision-Recall Curve** → `plots/precision_recall_curve.png`  
- **Evaluation Report** → `reports/evaluation_report.txt`

Main finding: **Threshold optimization reduced false negatives and improved Recall.**

---

##  Usage

1. Clone this repository:
```bash

git clone https://github.com/Sevak-Grigoryan/PNEUMONIA_DETECTION.git

```
```bash
cd PNEUMONIA_DETECTION
```

2. Activate virtual environment:
  
    Make sure you’re using Python 3.10 before installing.
```bash
py -3.10 -m venv venv
```
```bash
.\venv\Scripts\activate      
```
```bash
pip install -r requirements.txt
```

3. Train model:

```bash
   py scr/app.py
```

---

##  Research

Full research paper describing methodology and results:
📌 [`research/research.pdf`](research/research.pdf)

---