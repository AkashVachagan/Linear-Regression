import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

df = pd.read_csv("./dataset/age-vs-income.csv")

age = df['age'].values
income = df['income'].values

age_norm = (age - age.mean())/age.std()
income_norm = (income - income.mean())/income.std()

m = 0
c = 0
m_old = m 
m_new = c 
c_old = 0
c_new = 0
alpha = 0.1
n = len(age)

while True:
        y_pred = m * age_norm + c
        gradient_m = (2/n) * np.sum(age_norm * (y_pred - income_norm))
        gradient_c = (2/n) * np.sum(y_pred - income_norm)

        m -= alpha*gradient_m
        c -= alpha*gradient_c

        m_old = m_new
        m_new = m

        c_old = c_new
        c_new = c

        line = m * age_norm + c

        plt.clf()
        plt.scatter(age_norm, income_norm, color='black', label='x-y')
        plt.plot(age_norm, y_pred, color='red', label='fit')
        plt.xlabel('age')
        plt.ylabel('income')
        plt.title('Linear Regression')
        plt.legend()
        plt.pause(0.01)
        print("m= ", m, ", c=", c)

        if (abs(m_old-m_new) < 1e-6 and abs(c_old-c_new) < 1e-6):
            age_mean = age.mean()
            age_std = age.std()
            income_mean = income.mean()
            income_std = income.std()

            m_final = m * (income_std/age_std)
            c_final = income_std * (c - m * age_mean/age_std) + income_mean
            line_final = m_final * age + c_final
            plt.clf()
            plt.scatter(age, income, color='black', label='x-y')
            plt.plot(age, line_final, color='red', label='fit')
            plt.xlabel('age')
            plt.ylabel('income')
            plt.title('Linear Regression')
            plt.legend()
            print("final m = ", m_final, " final c = ", c_final)
            break
        
plt.show()
