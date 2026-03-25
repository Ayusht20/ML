import pandas as pd


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df=pd.read_csv("./student.csv")

sns.scatterplot(
    x="Previous_Score",
    y="Final_Result",
    data=df,
    alpha=0.5
)

plt.title("Privious_Score VS Final_Result")
plt.xlabel("Previous_Score")
plt.ylabel("Final_Result")
plt.show()

features=['Previous_Score','Final_Result']
label='Final_Result'
y=df[label]
x=df[features]

X_train,X_test,Y_train,Y_test = train_test_split(x,y,test_size=0.2,random_state=35)


model = LinearRegression()
model.fit(X_train,Y_train)

y_prad=model.predict(X_test)
