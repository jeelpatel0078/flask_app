from flask import Flask, render_template, request
from insurance_model import load_and_train, predict_charges, load_model, save_model

app = Flask(__name__)

# Load model from pickle, or train and save if it doesn't exist
model_bundle = load_model('model.pkl')
if model_bundle is None:
    print("Training model...")
    model_bundle = load_and_train()
    save_model(model_bundle, 'model.pkl')
    print("Model saved to model.pkl")
else:
    print("Model loaded from model.pkl")

SEX_OPTIONS = ['male', 'female']
SMOKER_OPTIONS = ['no', 'yes']
REGION_OPTIONS = ['southwest', 'southeast', 'northwest', 'northeast']


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None

    if request.method == 'POST':
        try:
            age = int(request.form['age'])
            sex = request.form['sex']
            bmi = float(request.form['bmi'])
            children = int(request.form['children'])
            smoker = request.form['smoker']
            region = request.form['region']

            input_data = {
                'age': age,
                'sex': sex,
                'bmi': bmi,
                'children': children,
                'smoker': smoker,
                'region': region,
            }

            prediction_value = predict_charges(input_data, model_bundle)
            prediction = f"${prediction_value:,.2f}"
        except Exception as exc:
            error = str(exc)

    return render_template(
        'index.html',
        prediction=prediction,
        error=error,
        sex_options=SEX_OPTIONS,
        smoker_options=SMOKER_OPTIONS,
        region_options=REGION_OPTIONS,
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True)
