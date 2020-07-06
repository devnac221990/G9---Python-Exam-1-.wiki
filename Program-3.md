# 3) Use the dataset in this link. Predict the temperature using the weather details specified in    the columns
Description of the dataset:
This dataset has 12 columns and we want to predict “Temperature (C)” using other independent variables.

a) Apply some Exploratory Data Analysis to draw some insight from the data
a) Visualize the data and draw the model line
b) Evaluate the model and try to interpret the performance that you get

# Program Description:

1) We start by importing the libraries required to read and import the data, to perform statistical analysis and plot the data 

2) Then we plot the correlation map to see the correlation between different variables with each other. 

3) The next step is to drop the column have null values or don’t have any correlation with the data and similar data columns for example summary and daily summary provide the same information so we can drop the data for daily summary.  

4) To visualize the data we use a histogram plot to visualize the data for pressure and see the distribution plot whether it is normalized or skewed.  

5) We have taken 2 different scenarios to predict and evaluate the model 

 A) In the first scenario, we use temperature as the target variable which is dependent and we check the linear regression with different independent variables 

Temperature with humidity 

Temperature with pressure  

Temperature with visibility   
B ) In the second scenario, we take the summary column as the target variable and predict the model to check the accuracy.

# Source Code Program:

#to plot the values
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import rcParams
# to import the dataset and read the data
import numpy as np
import pandas as pd
wd =pd.read_csv('C:/Users/Devna Chaturvedi/Desktop/Python Exam 1/question 3/weather.csv')
wd.head()
print(wd.head())
# to plot the correlation map
f,ax = plt.subplots(figsize=(18, 18))
sns.heatmap(wd.corr(), annot=True, linewidths=.5, fmt= '.1f',ax=ax)
plt.show()
wd.shape
print(wd.shape)
print(wd.info())
wd['Loud Cover'].value_counts()
wd.drop('Loud Cover',axis=1,inplace=True)
print(wd.shape)
# the loud cover axis consists of null values so will drop the column
rcParams['figure.figsize'] = 9, 9
wd.hist()
plt.show()

# Since the column of formatted date and daily summer is not essential it is dropped
wd.drop(['Formatted Date','Daily Summary'],axis=1,inplace=True)
wd.drop(['Wind Bearing (degrees)'],axis=1,inplace=True)
print(wd.shape)
wd.isnull().sum()
print(wd.isnull().sum())
print(wd['Precip Type'].value_counts())
wd['Precip Type'].fillna(method='ffill',inplace=True,axis=0)
wd['Precip Type'].value_counts()
wd.drop('Precip Type',axis=1,inplace=True)
pressure_median = wd['Pressure (millibars)'].median()

# pressure to plot the histogram since it cannot be zero as compared to other values like temperature which can be zero
def pressure(y):
    if y == 0:
        return y + pressure_median
    else:
        return y


wd["Pressure (millibars)"] = wd.apply(lambda row: pressure(row["Pressure (millibars)"]), axis=1)

rcParams['figure.figsize'] = 6, 4
wd['Pressure (millibars)'].hist()
plt.show()
# correlation between variables
# y is a dependent variable and x has independent variables
y=wd.iloc[:,0]
x=wd.iloc[:,2:]
print(x)
print(x.corr())
sns.regplot(x="Apparent Temperature (C)", y="Temperature (C)", data=wd);
plt.show()
# apparent temperature and temperature correlation is nearly equal to 1 so we remove the apparent temperature section
x.drop('Apparent Temperature (C)',axis=1,inplace=True)
x.shape
x_cols=x.columns
print(wd)
# training and testing the data

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.33,random_state=1)

# normalize the dataset with respect to the independent variables
from sklearn.preprocessing import StandardScaler


sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)

# Classifying the model to check

from sklearn.naive_bayes import GaussianNB

nb=GaussianNB()
# this part consists checking model
nb.fit(x_train,y_train)
y_pred = nb.predict(x_test)
from sklearn import metrics
print('The accuracy is:')
print(metrics.accuracy_score(y_test,y_pred)*100)
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
ls = linear_model.LinearRegression()
# the linear regression  model is used to check the correlation between temperature and other variables
# use the linear regression to determine the correlation between Humidity and temperature
X = wd["Humidity"].values.reshape(-1,1)
y = wd["Temperature (C)"].values.reshape(-1,1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, shuffle=True, random_state=0)
print("Linear Regression")
ls.fit(X_train, y_train)

print("Calculating some regression quality metrics for humidity")
y_pred = ls.predict(X_test)
print("MSE = ",mean_squared_error(y_test, y_pred))
print("R2 = ",r2_score(y_test, y_pred))
# use the linear regression to determine the correlation between pressure and temperature
X = wd["Pressure (millibars)"].values.reshape(-1,1)
y = wd["Temperature (C)"].values.reshape(-1,1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, shuffle=True, random_state=0)
print("Linear Regression")
ls.fit(X_train, y_train)
print("Calculating some regression quality metrics for pressure")
y_pred = ls.predict(X_test)
print("MSE = ",mean_squared_error(y_test, y_pred))
print("R2 = ",r2_score(y_test, y_pred))
# use the linear regression to determine the correlation between wind speed and temperature
X = wd["Visibility (km)"].values.reshape(-1,1)
y = wd["Temperature (C)"].values.reshape(-1,1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, shuffle=True, random_state=0)
print("Linear Regression")
ls.fit(X_train, y_train)
print("\n\nCalculating some regression quality metrics for visibility")
y_pred = ls.predict(X_test)
print("MSE = ",mean_squared_error(y_test, y_pred))
print("R2 = ",r2_score(y_test, y_pred))
sns.regplot(x="Humidity", y="Temperature (C)", data=wd);
plt.show()
sns.regplot(x="Visibility (km)", y="Temperature (C)", data=wd);
plt.show()

# Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Exam 1 Question 3.py"
                  Formatted Date  ...                      Daily Summary
0  2006-04-01 00:00:00.000 +0200  ...  Partly cloudy throughout the day.
1  2006-04-01 01:00:00.000 +0200  ...  Partly cloudy throughout the day.
2  2006-04-01 02:00:00.000 +0200  ...  Partly cloudy throughout the day.
3  2006-04-01 03:00:00.000 +0200  ...  Partly cloudy throughout the day.
4  2006-04-01 04:00:00.000 +0200  ...  Partly cloudy throughout the day.

[5 rows x 12 columns]
(96453, 12)
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 96453 entries, 0 to 96452
Data columns (total 12 columns):
 #   Column                    Non-Null Count  Dtype  
---  ------                    --------------  -----  
 0   Formatted Date            96453 non-null  object 
 1   Summary                   96453 non-null  object 
 2   Precip Type               95936 non-null  object 
 3   Temperature (C)           96453 non-null  float64
 4   Apparent Temperature (C)  96453 non-null  float64
 5   Humidity                  96453 non-null  float64
 6   Wind Speed (km/h)         96453 non-null  float64
 7   Wind Bearing (degrees)    96453 non-null  float64
 8   Visibility (km)           96453 non-null  float64
 9   Loud Cover                96453 non-null  float64
 10  Pressure (millibars)      96453 non-null  float64
 11  Daily Summary             96453 non-null  object 
dtypes: float64(8), object(4)
memory usage: 8.8+ MB
None
(96453, 11)
(96453, 8)
Summary                       0
Precip Type                 517
Temperature (C)               0
Apparent Temperature (C)      0
Humidity                      0
Wind Speed (km/h)             0
Visibility (km)               0
Pressure (millibars)          0
dtype: int64
rain    85224
snow    10712
Name: Precip Type, dtype: int64
       Apparent Temperature (C)  ...  Pressure (millibars)
0                      7.388889  ...               1015.13
1                      7.227778  ...               1015.63
2                      9.377778  ...               1015.94
3                      5.944444  ...               1016.41
4                      6.977778  ...               1016.51
...                         ...  ...                   ...
96448                 26.016667  ...               1014.36
96449                 24.583333  ...               1015.16
96450                 22.038889  ...               1015.66
96451                 21.522222  ...               1015.95
96452                 20.438889  ...               1016.16

[96453 rows x 5 columns]
                          Apparent Temperature (C)  ...  Pressure (millibars)
Apparent Temperature (C)                  1.000000  ...             -0.286078
Humidity                                 -0.602571  ...              0.039032
Wind Speed (km/h)                        -0.056650  ...             -0.251391
Visibility (km)                           0.381718  ...             -0.164598
Pressure (millibars)                     -0.286078  ...              1.000000

[5 rows x 5 columns]
             Summary  Temperature (C)  ...  Visibility (km)  Pressure (millibars)
0      Partly Cloudy         9.472222  ...          15.8263               1015.13
1      Partly Cloudy         9.355556  ...          15.8263               1015.63
2      Mostly Cloudy         9.377778  ...          14.9569               1015.94
3      Partly Cloudy         8.288889  ...          15.8263               1016.41
4      Mostly Cloudy         8.755556  ...          15.8263               1016.51
...              ...              ...  ...              ...                   ...
96448  Partly Cloudy        26.016667  ...          16.1000               1014.36
96449  Partly Cloudy        24.583333  ...          15.5526               1015.16
96450  Partly Cloudy        22.038889  ...          16.1000               1015.66
96451  Partly Cloudy        21.522222  ...          16.1000               1015.95
96452  Partly Cloudy        20.438889  ...          15.5204               1016.16

[96453 rows x 7 columns]
The accuracy is:
48.59880615771285
Linear Regression

Calculating some regression quality metrics for humidity
MSE =  54.716241119038216
R2 =  0.40040472046870645
Linear Regression

Calculating some regression quality metrics for pressure
MSE =  82.16827833867707
R2 =  0.09957791669388294
Linear Regression


Calculating some regression quality metrics for visibility
MSE =  76.87669387005134
R2 =  0.15756452183597358

Process finished with exit code 0
