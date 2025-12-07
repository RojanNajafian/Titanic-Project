#rojan Najafian
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("Titanic.csv", encoding="latin1")

print(df.columns)
df

df["Gender"] = df["Sex"].astype(str).str.lower()
df["gender_id"] = df["Sex"].map({"male":1, "female":0})
df[["Sex","gender_id"]].head()

encoder = LabelEncoder()
df["Embarked"] = df["Embarked"].fillna("Unknown")
df["Embarked_id"] = encoder.fit_transform(df["Embarked"].astype(str))

print("Encoded classes:", encoder.classes_)
df[["Embarked","Embarked_id"]].drop_duplicates().sort_values("Embarked_id")

total_people = df["Sex"].value_counts()                 
surv_by_gender = df[df["Survived"]==1]["Sex"].value_counts()  

Survived_percent = (surv_by_gender / total_people) * 100
print(Survived_percent)
Survived_percent.plot(kind="bar")
plt.ylabel("Survived percent")
plt.title("Survival percent by Gender")
plt.ylim(0,100)
plt.show()

total_class = df["Pclass"].value_counts()
surv_by_class = df[df["Survived"]==1]["Pclass"].value_counts()
Survived_percent_byclass = (surv_by_class / total_class) * 100
print(Survived_percent_byclass)
Survived_percent_byclass.plot(kind="bar")
plt.ylabel("Survived percent")
plt.title("Survival percent by Pclass")
plt.ylim(0,100)
plt.show()

total_place = df["Embarked"].value_counts()
surv_by_emb = df[df["Survived"]==1]["Embarked"].value_counts()
Survived_percent_byplace = (surv_by_emb / total_place) * 100
print(Survived_percent_byclass)
Survived_percent_byclass.plot(kind="bar")
plt.ylabel("Percent survived")
plt.title("Survival percent by place")
plt.ylim(0,100)
plt.show()
