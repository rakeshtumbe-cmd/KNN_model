import joblib
import pandas as pd


def predict_customer_category():
  model_filename = 'customer_knn_model.pkl'

  try:
    # Load the saved pipeline
    model = joblib.load(model_filename)
  except FileNotFoundError:
    print(
        f"Error: '{model_filename}' not found. Please run 'train_model.py'"
        ' first.'
    )
    return

  print('--- Customer Spending Category Predictor ---')
  try:
    income = float(
        input('Enter Customer Annual Income (in Lakhs, e.g., 48): ')
    )
    score = float(input('Enter Customer Spending Score (1-100, e.g., 52): '))

    # Create a DataFrame matching the training feature names
    input_data = pd.DataFrame(
        [[income, score]], columns=['Annual_Income', 'Spending_Score']
    )

    # Predict category
    prediction = model.predict(input_data)[0]
    print(f'\nPredicted Spending Category: **{prediction}**')

  except ValueError:
    print('Invalid input. Please enter numeric values.')


if __name__ == '__main__':
  predict_customer_category()
