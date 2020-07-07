# **Task 5 - Fifa Stats Dataset**

## Introduction

### After searching of Data for a long time. We found an interesting Data set from EA Sports, which includes the information about the players of one of the most popular video game in the world: Fifa 2019 (newer version available). Data contains information about the players there are lots of columns there – Name, team, logo, picture, Overall, Potential, Wage, Value, and other attributes for example how good player is in ball control or penalty taking. I was thinking this program would be good for scouts, to basically predict the overall potential for players. So, our target variable is Potential in this case but we can also explore other stuff, for example, we can explore the wage, value, or other parameters. 

## **DATA**
### About 18K players info, 50+ columns
[FifaStatistics.csv - Click this to access data](https://github.com/devnac221990/G9---Python-Exam-1-/blob/master/Source%20Code/Task%205/FifaStats.csv)


## **Step 1:**
### Since the data has lots of values that needs to be formatted or even discarded we preprocessed data. So that wages were in ${amount}K or ${amount}M, also height and weight needed to be formatted initial code is to clean up data because some of the data are just useless.

![Cleaning Image Here](aa) 

## **Step 2:**
### Heat map of correlated values:

![](https://github.com/devnac221990/G9---Python-Exam-1-/blob/master/Documentation/Screenshot/Task%205/heatmap.png?raw=true)

### This Map is not telling much but the right bottom color is highly correlated. I also explored the top 10 correlated values to Value, Wage, and Potential and the results I got from those correlations are below.

![](https://github.com/devnac221990/G9---Python-Exam-1-/blob/master/Documentation/Screenshot/Task%205/corr.png?raw=true)

### Even though there are higher correlation values in Value and Wage I still decided to train the model on Potential.

## **Step 3: Training model with 4 different Algorithms - Naïve Bayes, KNN and SVM (Linear and RBF)**

### Results Below

![](https://github.com/devnac221990/G9---Python-Exam-1-/blob/master/Documentation/Screenshot/Task%205/Results.png?raw=true)


# **Summary**
### Summarizing the results none of them were very accurate, but I think if I used scaler or PCA it might give me better results.  Also, the SVM linear method was running very long time (about an hour). I think KNN accuracy is decent out of all.

