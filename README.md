# ShegerSmart
### AI-Based Public Transport Travel-Time Prediction and Departure Recommendation System

## 1. Project Overview

ShegerSmart is a machine-learning-based system designed to predict travel times for Addis Ababa public transport routes and recommend suitable departure times.

The project uses historical GPS data from the Addis Ababa Sheger public transport system to estimate how long a journey may take between selected locations.

Its goal is to help passengers make better travel decisions by providing estimated journey durations and identifying potentially better departure times.

## 2. Problem Statement

Public transport passengers may experience uncertainty when planning their journeys because travel duration can vary depending on the route, departure time, and day of the week.

ShegerSmart explores how historical transportation data and machine learning can help address this problem through travel-time prediction and departure-time recommendations.

## 3. Main Features

- **Travel-Time Prediction:** Estimates journey duration between selected starting and destination locations.
- **Departure-Time Recommendation:** Evaluates different departure times and recommends the time with the lowest predicted travel duration.
- **Top 5 Recommendations:** Displays five promising departure-time options.
- **Interactive Application:** Provides a user interface developed with Streamlit.
- **Data Visualization:** Includes graphs and analysis of model performance and predictions.

## 4. Dataset

The project uses the Addis Ababa Sheger Public Transport GPS dataset.

- **Contributor:** Habtu Reda
- **Source:** Mendeley Data
- **DOI:** [10.17632/j9gn99p6kr.1](https://doi.org/10.17632/j9gn99p6kr.1)
- **Original records:** 140,707
- **Records used for modeling:** 131,087

The dataset contains historical GPS-based transportation information, including journey times, mileage, coordinates, and temporal information.

## 5. Machine Learning Approach

Several machine-learning models were explored and evaluated during the project.

The final selected model is **Random Forest Regressor**, configured with 500 decision trees.

The model uses seven input features:

1. Day of Week
2. Beginning Time (minutes)
3. Mileage
4. Initial Latitude
5. Initial Longitude
6. Final Latitude
7. Final Longitude

**Target variable:** Total Travel Time.

### Model Performance

| Evaluation Metric | Result |
|---|---:|
| MAE | Approximately 2.92 minutes |
| RMSE | Approximately 6.75 minutes |
| R² Score | Approximately 0.9403 |

These results represent performance on the project's test dataset. The R² score measures how much of the variation in travel time is explained by the model; it is not prediction accuracy in percentage.

## 6. Departure-Time Recommendation

ShegerSmart evaluates 49 candidate departure times between 06:00 and 18:00, using 15-minute intervals.

For each candidate time, the model predicts the expected journey duration. The system then identifies the departure time with the lowest predicted travel time and displays the Top 5 alternatives.

## 7. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## Application Interface

![ShegerSmart Application Interface](images/application_interface.png)

## Model Visualizations

### Actual vs. Predicted Travel Time
![Actual vs Predicted](images/actual_vs_predicted.png)

### Feature Importance
![Feature Importance](images/feature_importance.png)

### Departure-Time Recommendation
![Departure Time](images/departure_time_prediction.png)

## 8. Project Structure

```text
ShegerSmart/
│
├── README.md
├── app.py
├── Transportation__Project.ipynb
├── requirements.txt
│
├── images/
│   ├── project_overview.png
│   ├── application_interface.png
│   ├── prediction_results.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── prediction_error.png
│   └── departure_time_prediction.png
│
├── data/
│   ├── route_mileage.csv
│   └── location_mapping.csv
│
├── outputs/
│   └── departure_time_predictions.csv
│
├── models/
│   └── transportation_rf_500_trees_compressed.pkl
│
└── reports/
    └── ShegerSmart_Final_Report.docx
```

*Note: This is the intended project organization. The actual repository contents may differ as files are uploaded.*

## 9. Running the Application

### Step 1: Clone the repository

```bash
git clone https://github.com/blen1717/ShegerSmart.git
```

### Step 2: Open the project folder

```bash
cd ShegerSmart
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```bash
streamlit run app.py
```

The saved model and required CSV files must be available in the paths expected by the application.

## 10. Project Limitations

- Predictions are based on historical transportation data.
- The current prototype does not use live GPS tracking.
- It does not incorporate real-time traffic or weather information.
- Prediction performance may vary on journeys or conditions not represented in the training data.
- The application is a prototype and has not yet been deployed as a public transport service.

## 11. Future Improvements

- Integrate real-time GPS data.
- Explore traffic and weather information.
- Improve predictions using additional transportation data.
- Develop a more accessible passenger-facing application.
- Evaluate hybrid machine-learning approaches.
- Explore deployment for practical use.

## 12. Author

**Blen Assefa**

Computer Science and Engineering Student  
Adama Science and Technology University (ASTU)

GitHub: [@blen1717](https://github.com/blen1717)

---

*ShegerSmart — Making public transport journey planning smarter through data and machine learning.*
