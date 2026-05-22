from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open('model.pkl', 'rb'))
le_gender = pickle.load(open('gender.pkl', 'rb'))
le_activity = pickle.load(open('activity.pkl', 'rb'))
le_goal = pickle.load(open('goal.pkl', 'rb'))
le_recommendation = pickle.load(open('recommendation.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    age = int(request.form['age'])
    gender = request.form['gender']
    height = int(request.form['height'])
    weight = int(request.form['weight'])
    activity = request.form['activity']
    goal = request.form['goal']

    gender_encoded = le_gender.transform([gender])[0]
    activity_encoded = le_activity.transform([activity])[0]
    goal_encoded = le_goal.transform([goal])[0]

    prediction = model.predict([[
        age,
        gender_encoded,
        height,
        weight,
        activity_encoded,
        goal_encoded
    ]])

    result = le_recommendation.inverse_transform(prediction)[0]

    bmi = weight / ((height / 100) ** 2)

    return render_template(
        'result.html',
        result=result,
        bmi=round(bmi, 2)
    )

if __name__ == '__main__':
    app.run(debug=True)