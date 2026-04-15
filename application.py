import pickle
from flask import Flask, request, render_template

application = Flask(__name__)
app = application

# Load model and scaler
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
standard_scaler = pickle.load(open('models/scaler.pkl', 'rb'))

# Home Page
@app.route("/")
def index():
    return render_template('home.html')

# Prediction Route
@app.route('/predictdata', methods=['POST'])
def predict_datapoint():
    Temperature = float(request.form.get('Temperature'))
    RH = float(request.form.get('RH'))
    Ws = float(request.form.get('Ws'))
    Rain = float(request.form.get('Rain'))
    FFMC = float(request.form.get('FFMC'))
    DMC = float(request.form.get('DMC'))
    ISI = float(request.form.get('ISI'))
    Classes = float(request.form.get('Classes'))
    Region = float(request.form.get('Region'))

    new_data_scaled = standard_scaler.transform(
        [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]]
    )

    result = ridge_model.predict(new_data_scaled)[0]

    return render_template('home.html', results=result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)