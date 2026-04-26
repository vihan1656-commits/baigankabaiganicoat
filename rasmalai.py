import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
df = pd.read_csv('data.csv')
x = df[['HoursStudied']]
y = df['ExamScore']
x_train , x_test , y_train , y_test = train_test_split(x , y , test_size = 0.2 , random_statae = 42)
model = LinearRegression ()
model.fit(x_train , y_train)
st.title('Exam score predictor')
st.write('Enter hours studied to predict the score .')
hours = st.number_input('Hours Studied :' , min_value = 0.0 , step = 0.1)
if st.button('Predicted score'):
    predicted_score = model.predict([[hours]]) [0]
    st.success(f"Predicted score: {predicted_score:.2f} ")
st.write('### Sample training data ')
st.dataframe(df)
             
