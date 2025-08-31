# Decision tree / random forest with k-fold validation from scratch 
A decision tree and random forest from scratch using NumPy, 
Pandas, Matplotlib, and Seaborn 

## Installation
```bash
Python 3.11.9
pip install -r requirements.txt
```

## Project structure
```
Project/
│── README.md
│── requirements.txt
│── main.py
│
├── Data/
│   ├── raw_data/
│   │   ├── parkinsons.data
│   │   └── parkinsons.names
│   │
│   └── processed_data/
│       ├── training_data.csv
│       └── testing_data.csv
│
├── model/
│   └── random_forest.py
│
├── preprocessing/
│   └── preprocessing.py
│
├── utils/
│   └── k_fold_validation.py
│
└── plots/
    └── confusion_matrix.png
```

## How to use
Run the following command to train and test the model:
`python main.py`

## Results
The baseline accuracy of predicting only 
the majority class was 0.7143

### Decision tree
- k-fold validation accuracy: 0.7515
- test accuracy: 0.7857

### Random forest 
- k-fold validation accuracy: 0.9469
- testing accuracy: 0.6905

- weighted f1: 0.6178

### Baseline
- majority class accuracy: 0.7143

#### Confusion matrix
![Random Forest Confusion Matrix](plots/confusion_matrix.png)

### Interpretation 
The decision tree may have overfit to the data explaining
the discrepancy between the test accuracy and the k-fold accuracy.
The random forest appears biased towards predicting the majority class.
This could be due to the small dataset as well as a biased shuffle 
which led to an unbalanced distribution of samples. This may also 
explain the discrepancy between the single random forest and the k-fold 
forest. 

## Acknowledgements
Dataset sourced from [UCI Machine Learning Repository](https://doi.org/10.24432/C59C74)

>Max A. Little, Patrick E. McSharry, Eric J. Hunter, Lorraine O. Ramig (2008), 
>'Suitability of dysphonia measurements for telemonitoring of Parkinson's disease', 
>IEEE Transactions on Biomedical Engineering (to appear).

## Author 
George Peregoy