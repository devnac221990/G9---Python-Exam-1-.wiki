# Task 1 - Identifying Fraud and Non-Fraud Transactions

### It is important that credit card companies are able to recognize fraudulent credit card transactions so that customers are not charged for items that they did not purchase.  

## Description of the dataset

### 1)Time: Number of seconds elapsed between this transaction and the first transaction in the dataset 

### 2)V1-V28: Result of a PCA Dimensionality reduction to protect user identities and sensitive features  

### a)     Apply Any classification of your choice (KNN, Naïve Bayes, SVM, Random Forest, …) and report the performance 

### b)     Visualize the number of samples per class (This is a binary classification, 0: Non-Fraud and 1: Fraud) and report your observation 

### c)               This dataset is the unbalanced meaning we don’t have equal number of samples per class. Consequently, we need specific techniques when dealing with an unbalanced dataset. Please study one of the techniques or challenges we face while working on an unbalanced dataset and discuss it shortly. 

# **Solution**

### 1)  For this Data Set, I chose to use the SVM linear kernel model to fit my data in and it gave me pretty good results: about 99.8% accuracy. 

![Results](https://github.com/devnac221990/G9---Python-Exam-1-/blob/master/Documentation/Screenshot/Task%201/1.png?raw=true)

### 2) **Visualizing Data**

### Only Fraud Data – 492 samples

![](https://raw.githubusercontent.com/devnac221990/G9---Python-Exam-1-/master/Documentation/Screenshot/Task%201/Fraud.bmp)

### Non Fraud Data - 284315

![](https://github.com/devnac221990/G9---Python-Exam-1-/blob/master/Documentation/Screenshot/Task%201/Legit.png?raw=true)

### 3) As we see the Data is Highly unbalanced 492 / (284315+492) which is clearly not 50% not even close. So, to solve this problem I used balancing technique – Under Sampling.  So, the technique is to randomly choose the same amount of data as we have in Fraud Samples and then mix with Fraud Samples. Then train data on this dataset so basically 492x2=984 samples and 50:50 Distribution. The results we’ve got are below. 

![](https://raw.githubusercontent.com/devnac221990/G9---Python-Exam-1-/master/Documentation/Screenshot/Task%201/Balanced.bmp)




