# pip install scikit-learn==1.6.1
# pip install numpy
# pip install flask


# load packages==============================================================
from flask import Flask, render_template, request,jsonify
import random
import pickle
import numpy as np

app = Flask(__name__)

# Load the scaler, label encoder, model, and class names=====================
scaler = pickle.load(open("Models/scaler.pkl", 'rb'))
model = pickle.load(open("Models/model.pkl", 'rb'))
class_names = ['Lawyer', 'Doctor', 'Government Officer', 'Artist', 'Unknown',
               'Software Engineer', 'Teacher', 'Business Owner', 'Scientist',
               'Banker', 'Writer', 'Accountant', 'Designer',
               'Construction Engineer', 'Game Developer', 'Stock Investor',
               'Real Estate Developer']

# Recommendations ===========================================================
def Recommendations(gender, part_time_job, absence_days, extracurricular_activities,
                    weekly_self_study_hours, math_score, history_score, physics_score,
                    chemistry_score, biology_score, english_score, geography_score,
                    total_score, average_score):
    # Encode categorical variables
    gender_encoded = 1 if gender.lower() == 'female' else 0
    part_time_job_encoded = 1 if part_time_job else 0
    extracurricular_activities_encoded = 1 if extracurricular_activities else 0

    # Create feature array
    feature_array = np.array([[gender_encoded, part_time_job_encoded, absence_days, extracurricular_activities_encoded,
                               weekly_self_study_hours, math_score, history_score, physics_score,
                               chemistry_score, biology_score, english_score, geography_score, total_score,
                               average_score]])

    # Scale features
    scaled_features = scaler.transform(feature_array)

    # Predict using the model
    probabilities = model.predict_proba(scaled_features)

    # Get top five predicted classes along with their probabilities
    top_classes_idx = np.argsort(-probabilities[0])[:5]
    top_classes_names_probs = [(class_names[idx], probabilities[0][idx]) for idx in top_classes_idx]

    return top_classes_names_probs


@app.route('/')
def home():
    return render_template('home.html')

@app.route('/recommend')
def recommend():
    return render_template('recommend.html')

@app.route('/pred', methods=['POST','GET'])
def pred():
    if request.method == 'POST':
        gender = request.form['gender']
        part_time_job = request.form['part_time_job'] == 'true'
        absence_days = int(request.form['absence_days'])
        extracurricular_activities = request.form['extracurricular_activities'] == 'true'
        weekly_self_study_hours = int(request.form['weekly_self_study_hours'])
        math_score = int(request.form['math_score'])
        history_score = int(request.form['history_score'])
        physics_score = int(request.form['physics_score'])
        chemistry_score = int(request.form['chemistry_score'])
        biology_score = int(request.form['biology_score'])
        english_score = int(request.form['english_score'])
        geography_score = int(request.form['geography_score'])
        total_score = float(request.form['total_score'])
        average_score = float(request.form['average_score'])

        recommendations = Recommendations(gender, part_time_job, absence_days, extracurricular_activities,
                                          weekly_self_study_hours, math_score, history_score, physics_score,
                                          chemistry_score, biology_score, english_score, geography_score,
                                          total_score, average_score)

        return render_template('results.html', recommendations=recommendations)
    return render_template('home.html')

# # Predefined responses
responses = {
    "hello": [
        "Hello! 👋 How can I assist you today?",
        "Hi there! 🙋‍♂️ Welcome to CareerBot. How can I help?",
        "Hey! 😊 Ready to explore your career path?",
        "Hi! 🎯 Need help finding the right career?",
        "Hii! 🤖 I'm CareerBot, here to guide your future!"
    ],

    "how are you": [
        "I'm just a bot 🤖, but I'm always here to help! 💪",
        "Feeling great! 😎 Helping people with career choices is what I do best! 🚀",
        "I’m functioning at optimal efficiency! ⚙️ What about you? 😊"
    ],

    "bye": [
        "Goodbye! 👋 Have a great day! 🌟",
        "See you soon! 👀 Hope I could help with your career journey. 💼",
        "Bye! ✨ Remember, the best way to predict the future is to create it! 🚀"
    ],

    "career advice": [
        "🧭 Choosing the right career depends on your skills and interests. Try our recommendation tool to get the best career recommendation! 💡",
        "📘 I can suggest career options based on your academic strengths! Try our recommendation tool.",
        "🎯 Your ideal career should align with your strengths and passions. Try our recommendation tool to get the best career recommendation!"
    ],

    "best career for me": [
        "🤔 That depends! What are your strengths? I can analyze your skills and suggest suitable careers! 📊",
        "🧠 Tell me about your interests, and I'll recommend a career path that matches your skills. 💼",
        "✨ I can help! Try our AI Career Recommendation Tool to find the best fit for you. 🔍"
    ],

    "job opportunities": [
        "💼 Some high-demand careers include AI, Data Science, Cybersecurity, and Digital Marketing! 📈",
        "🌐 Looking for job opportunities? I can suggest fields with growing demand, like Software Engineering, Healthcare, and Finance.",
        "🔎 The best job opportunities depend on your skills! What field are you interested in?"
    ],

    "study recommendations": [
        "💻 To become a Software Engineer, focus on Python, Java, and Data Structures.",
        "🧠 Interested in AI? Learn Machine Learning, Deep Learning, and Python!",
        "📚 To excel in business, study courses in Marketing, Finance, and Entrepreneurship."
    ],

    "skills needed": [
        "🎓 Different careers require different skills! For software development, learn coding; for business, focus on leadership and strategy.",
        "🛠️ Some valuable skills across careers include Problem-Solving, Communication, and Adaptability.",
        "🤖 Want to enter the AI field? Develop skills in Python, Machine Learning, and Data Science!"
    ],

    "motivation": [
        "💪 Don't stress! Every career journey is unique. Keep learning and improving! 🌟",
        "🔥 Failures are just stepping stones! Keep working towards your goals. 🚶‍♂️🚀",
        "🎯 Success comes from perseverance and learning. You’ve got this! 🙌"
    ],

    "default": [
        "🤔 I'm not sure I understand. Could you please rephrase?",
        "❓ Can you provide more details? I'd love to help!",
        "That’s an interesting question! Let me think... 🤖💭"
    ]
}



# Function to get chatbot response
def get_response(user_input):
    user_input = user_input.lower()
    for key in responses.keys():
        if key in user_input:
            return random.choice(responses[key])
    return random.choice(responses["default"])

@app.route('/chat', methods=['GET'])
def chatbot():
    return render_template('chat.html')

@app.route('/chatbot', methods=['POST'])
def chat():
    data = request.get_json()
    if not data:
        return jsonify({"response": "Invalid request. No data received."})

    user_message = data.get("message")
    if not user_message:
        return jsonify({"response": "Please enter a message."})

    bot_response = get_response(user_message)
    return jsonify({"response": bot_response})




if __name__ == '__main__':
    app.run(debug=True)

