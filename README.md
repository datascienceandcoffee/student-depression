
## How well do academic pressure, financial stress and lifestyle factors classify recorded depression status? ([View the analysis notebook](Student_Depression_Analysis_Colab.ipynb)) 

[View the dataset](Student_Depression_Dataset.csv)





<br>

<p align="center">
  <img src="college.png" alt="Classifying Depression in Students" width="700">
</p>      
<br>

<p align="center">
  <a href="#summary"> Summary </a> •
  <a href="#data"> Getting data </a> •
  <a href="#datainfo"> Data Features</a> •
  <a href="#toolsused"> Tools Used </a> •
  <a href="#dq"> Data Quality Checks </a> •
  <a href="#cleaning"> Cleaning Data </a> •
  <a href="#fe"> Feature Engineering </a> •
  <a href="#TT"> Training and Test Split </a> •
  <a href="#EDA"> EDA </a> •
  <a href="#PS"> Predictor Scenarios </a> •
  <a href="#pre"> Preprocessing </a> •
  <a href="#MD"> Model Development </a> •
  <a href="#CV"> Cross Validation </a> •
  <a href="#ME"> Model Evaluation </a> •
  <a href="#CONC"> Conclusion </a> •
</p>





<a id = 'summary'></a>
## Summary
This project explored how academic pressure, financial stress and lifestyle factors were associated with recorded depression in students. It aimed to identify patterns in the data and compare logistic regression with random forest to assess whether a more complex model improved classification. The analysis also considered model errors, differences between student groups and the limitations of using the findings beyond this dataset.






<a id = 'data'></a>
## Getting data

The Student Depression Dataset is a public dataset, which is stored in Kaggle.
[View the open Dataset]  (https://www.kaggle.com/datasets/hopesb/student-depression-dataset/data)





<a id = 'datainfo'></a>
## Features
| Feature | Description |
|---|---|
| id | Identifier for each record. |
| Gender | Recorded gender. |
| Age | Age in years. |
| City | Recorded city of residence. |
| Profession | Recorded profession, used to select student records. |
| Academic Pressure | Numerical rating of academic pressure. |
| Work Pressure | Numerical rating of work pressure. |
| CGPA | Cumulative Grade Point Average, representing academic performance. |
| Study Satisfaction | Numerical rating of satisfaction with studies. |
| Job Satisfaction | Numerical rating of job satisfaction. |
| Sleep Duration | Reported sleep duration category. |
| Dietary Habits | Reported dietary habits category. |
| Degree | Recorded qualification or education programme. |
| Have you ever had suicidal thoughts ? | Recorded Yes/No answer about having experienced suicidal thoughts. |
| Work/Study Hours | Reported hours spent working or studying. |
| Financial Stress | Numerical rating of financial stress. |
| Family History of Mental Illness | Recorded Yes/No answer about family history of mental illness. |
| Depression | Recorded outcome label: 1 indicates depression and 0 indicates no depression; not a confirmed clinical diagnosis. |





## Loading the Data

```python
import pandas as pd

df = pd.read_csv("Student_Depression_Dataset.csv")
df.head()
```
## Dataset Preview

![First few rows of the student depression dataset](df_head.png)

### Record Count

```python
print(f"Number of records: {len(df):,}")
```
![First few rows of the student depression dataset](number_of_records.png)







<a id = 'dq'></a>
## Tools Used


| Tool | Purpose |
|---|---|
| Databricks | Ran the Python notebook and displayed code, explanations and results. |
| Python | Prepared, explored and modelled the data. |
| pandas | Loaded the CSV and cleaned and organised the data. |
| NumPy | Supported numerical calculations. |
| Matplotlib and seaborn | Created charts to explore patterns and communicate findings. |
| scikit-learn | Provided preprocessing, logistic regression, random forest and model evaluation. |
| statsmodels | Calculated adjusted odds ratios and confidence intervals. |
| Google Colab| Allowed Python notebook to be accessible for portfolio. |
| GitHub | Presented the project, notebook and visualisations. |







<a id = 'toolsused'></a>
## Data Quality Checks
Checking for Missing Values
```python
def missing_summary(data):
    # Count nulls, blank strings and the text nan for every column.
    as_text = data.astype(str).apply(lambda s: s.str.strip().str.lower())
    missing = data.isna() | as_text.isin(["", "nan"])
    counts = missing.sum().reset_index()
    counts.columns = ["column_name", "missing_count"]
    counts["missing_percent"] = (100 * counts["missing_count"] / len(data)).round(2)
    return counts.sort_values("missing_count", ascending=False)

display(missing_summary(df))

```

![DQ Checks](missing_summary.png)

Checking for Duplicates 

```python
print("Extra exact duplicates:", n_raw - len(df.drop_duplicates()))
print("Extra repeated answer rows, ignoring id:", n_raw - len(df.drop_duplicates(subset=content_cols)))
```
![DQ Checks](duplicates.png)





<a id = 'cleaning'></a>
## Data Cleaning


| Action | Reason | Records or values affected |
|---|---|---:|
| Removed non student records | Kept the analysis focused on students | 31 records removed |
| Changed “Others” in Sleep Duration to missing | The answer did not specify a sleep category | 18 values |
| Changed “Others” in Dietary Habits to missing | The answer did not specify a dietary category | 12 values |
| Changed “Others” in Degree to missing | The qualification was unclear | 35 values |
| Removed Work Pressure and Job Satisfaction | These columns had little variation in the student sample | 2 columns |

The original dataset contained **27,901 records**.
After cleaning, **27,870 records remained**.
Changing individual answers to missing did not remove additional rows.

No exact duplicates or repeated answer rows were found.
Older students and zero ratings were retained and assessed through
sensitivity checks.

```python
clean_df = df.copy()

# Trim text columns; empty strings become missing
for c in string_cols:
    trimmed = clean_df[c].astype("object").map(lambda v: v.strip() if isinstance(v, str) else v)
    clean_df[c] = trimmed.replace("", np.nan)

# Convert numeric predictors and the outcome to numbers; unparseable values become missing
for c in numeric_features + [TARGET]:
    clean_df[c] = pd.to_numeric(clean_df[c], errors="coerce")



    # Record the original number of rows
audit = [{"step": "Raw file", "records": n_raw}]

# Keep students only
clean_df = clean_df.loc[
    clean_df["Profession"].str.lower() == "student"
].copy()

audit.append({"step": "Keep students", "records": len(clean_df)})

# Keep valid outcomes and remove work columns
clean_df = clean_df.loc[clean_df[TARGET].isin([0, 1])].copy()
clean_df = clean_df.drop(columns=["Work Pressure", "Job Satisfaction"])

audit.append({
    "step": "Keep valid outcomes; remove work columns",
    "records": len(clean_df)
})

# Count unclear answers, then replace them with missing values
columns = ["Sleep Duration", "Dietary Habits", "Degree"]

changes = (
    clean_df[columns].eq("Others").sum()
    .rename_axis("column")
    .reset_index(name="values_changed")
)

clean_df[columns] = clean_df[columns].replace("Others", np.nan)

n_clean = len(clean_df)
audit.append({
    "step": "Replace unclear answers; retain rows",
    "records": n_clean
})

# Display the cleaning audit
audit_table = pd.DataFrame(audit)
audit_table["records_removed"] = (
    audit_table["records"].diff().fillna(0).astype(int) * -1
)

display(audit_table)
display(changes)
display(missing_summary(clean_df))
display(clean_df[numeric_features].describe())


```

![Cleaning](data_cleaning.png)





<a id = 'fe'></a>
## Feature Engineering
Feature engineering was done to turn the original answers into useful model inputs.
- Sleep and diet: converted words into ordered numbers so the models could use them.
- Degree: grouped many qualification titles into four levels, reducing small categories.
- Suicidal thoughts: converted Yes/No into 1/0 so models could be compared with and without this answer.
- Other categories: encoded as numerical columns because the models cannot use text directly.
- Scaling: put numerical inputs on a comparable scale for logistic regression.
  
```python
sleep_map = {"Less than 5 hours": 1.0, "5-6 hours": 2.0, "7-8 hours": 3.0, "More than 8 hours": 4.0}
diet_map = {"Unhealthy": 0.0, "Moderate": 1.0, "Healthy": 2.0}
postgraduate_degrees = ["MSc", "MCA", "M.Tech", "M.Ed", "M.Pharm", "M.Com", "MBA", "MA", "MD", "LLM", "MHM", "ME"]


def degree_level(degree):
    if pd.isna(degree):
        return np.nan
    if degree == "Class 12":
        return "School"
    if degree == "PhD":
        return "Doctoral"
    if degree in postgraduate_degrees:
        return "Postgraduate"
    return "Undergraduate"


clean_df["Sleep Ordinal"] = clean_df["Sleep Duration"].map(sleep_map)    # unlisted or missing answers become missing
clean_df["Diet Ordinal"] = clean_df["Dietary Habits"].map(diet_map)
clean_df["Degree Level"] = clean_df["Degree"].map(degree_level)
clean_df["Suicidal Thoughts"] = clean_df[SUICIDAL_COL].map({"Yes": 1.0, "No": 0.0})

# Safety check: every real (non-missing) answer must have been mapped
for source, output in [("Sleep Duration", "Sleep Ordinal"), ("Dietary Habits", "Diet Ordinal")]:
    unmapped = int((clean_df[source].notna() & clean_df[output].isna()).sum())
    assert unmapped == 0, f"{unmapped} {source} answers were not mapped; check spelling in the mapping."

print("Degree grouping (review that each degree sits in a sensible level):")
display(clean_df.groupby(["Degree Level", "Degree"], dropna=False).size().reset_index(name="count"))

# Final predictor lists used by the models (City is excluded from all model inputs)
model_numeric_features = numeric_features + ["Sleep Ordinal", "Diet Ordinal"]
model_categorical_features = ["Gender", "Degree Level", "Family History of Mental Illness"]
```






<a id = 'TT'></a>
### Training and Test Split
A stratified split allocated 80% of records to training and 20% to
testing, keeping similar proportions of depression labels in both sets.

Training data was used for exploration, preprocessing, tuning and model
selection. Test data was kept separate for final evaluation.


```python
train_pd, test_pd = train_test_split(clean_df, test_size=0.2, random_state=SEED, stratify=clean_df[TARGET])
train_pd = train_pd.reset_index(drop=True)
test_pd = test_pd.reset_index(drop=True)

for name, data in [("Training", train_pd), ("Test", test_pd)]:
    print(name, len(data))
    split_balance = data[TARGET].astype(int).value_counts().sort_index().rename("count").to_frame()
    split_balance["percentage"] = (100 * split_balance["count"] / len(data)).round(2)
    display(split_balance)
```
![TT](training_test.png)






<a id = 'EDA'></a>
## Exploratory Data Analysis


EDA was carried out on the training data to explore distributions,
unusual values and relationships with recorded depression.

The analysis included:

- Checking the outcome balance: 58.3% of training records had a
  depression label and 41.7% did not.
![Cleaning](outcome_balance.png)
  
- Using histograms and box plots to examine numerical variables.
  Unusual ages were reviewed and retained because mature students
  can be students.
- Comparing recorded depression percentages across academic pressure
  and financial stress ratings. Higher ratings were associated with
  higher percentages of depression labels.
![EDA](depression_categories.png)
  
- Exploring differences by sleep duration, dietary habits, study
  satisfaction and family history of mental illness.

  
- Using a correlation heatmap to examine relationships. Academic
  pressure had the strongest positive correlation with recorded
  depression (0.47), followed by financial stress (0.37).
![EDA](correlation_heatmap.png)

Recorded depression increased from 19.5% at academic pressure level 1 to 85.8% at level 5. This supports further investigation of academic pressure, but the comparison does not account for other factors or establish causation.
These comparisons describe patterns within the dataset. They do not establish that any factor causes
depression.





<a id = 'PS'></a>
### Predictor Scenarios

Two sets of predictors were prepared:

- **Scenario A:** Included the suicidal thoughts answer.
- **Scenario B:** Excluded this answer and was used for the main analysis,
  because it may reflect symptoms closely linked to depression.

The identifier, City, Profession, Work Pressure and Job Satisfaction
were excluded from model inputs.

```python
SCENARIOS = {
    "A": {"label": "A: including suicidal thoughts",
          "numeric": model_numeric_features + ["Suicidal Thoughts"]},
    "B": {"label": "B: excluding suicidal thoughts (main)",
          "numeric": model_numeric_features},
}
MAIN = "B"


def prepare_predictors(data, numeric_cols, categorical_cols):
    """Return the predictor columns with numeric types enforced and missing categories set to 'Unknown'."""
    result = data[numeric_cols + categorical_cols].copy()
    for c in numeric_cols:
        result[c] = pd.to_numeric(result[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c in categorical_cols:
        result[c] = result[c].fillna("Unknown").astype(str)    # fixed value, learns nothing from test data
    return result


y_train = train_pd[TARGET].astype(int)
y_test = test_pd[TARGET].astype(int)
X_train = {k: prepare_predictors(train_pd, cfg["numeric"], model_categorical_features) for k, cfg in SCENARIOS.items()}
X_test = {k: prepare_predictors(test_pd, cfg["numeric"], model_categorical_features) for k, cfg in SCENARIOS.items()}

assert set(y_train.unique()) == {0, 1}, "Training needs both outcome classes."
assert set(y_test.unique()) == {0, 1}, "Test needs both outcome classes."
for k, cfg in SCENARIOS.items():
    assert not X_train[k][cfg["numeric"]].isna().all().any(), "Review entirely missing numeric columns."
print("Training:", len(train_pd), "Test:", len(test_pd))
```

| Dataset | Number of records |
|---|---:|
| Training | 22,296 |
| Test | 5,574 |
| **Total** | **27,870** |







<a id = 'pre'></a>
### Preprocessing

- Missing numerical values were replaced with training medians.
- Missing categorical answers were labelled “Unknown”.
- Categorical variables were converted into numerical columns using
  one hot encoding.
- Numerical inputs were standardised for logistic regression.
  Random forest did not require scaling.

Imputation, encoding and scaling were fitted within each cross
validation training fold. This prevented validation and test data
from influencing the fitted preprocessing steps.

```python
COMPLEXITY_ORDER = ["Logistic regression", "Random forest"]


def make_preprocessor(numeric_cols, categorical_cols, scale_numeric=False):
    """Column preparation: median-impute numerics (optionally scale them) and one-hot encode categories."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:                                   # older scikit-learn versions use `sparse`
        encoder = OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric_cols),
        ("categorical", encoder, categorical_cols),
    ])


def make_search_specs(numeric_cols):
    """Return {model name: (pipeline, tuning grid)} for the two candidate models."""
    def pre(scale):
        return make_preprocessor(numeric_cols, model_categorical_features, scale_numeric=scale)
    return {
        "Logistic regression": (
            Pipeline([("preprocess", pre(True)),
                      ("model", LogisticRegression(max_iter=3000, solver="lbfgs", random_state=SEED))]),
            {"model__C": [0.1, 1.0, 10.0]}),
        "Random forest": (
            Pipeline([("preprocess", pre(False)),
                      ("model", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))]),
            {"model__max_depth": [8, None], "model__min_samples_leaf": [5, 20]}),
    }

```






<a id = 'MD'></a>
## Model Development

Two models were compared:

- **Logistic regression:** A simpler model that is easier to explain.
- **Random forest:** A more complex model that can capture patterns
  and interactions that logistic regression may miss.

A baseline model predicted the most common outcome, providing a
reference for comparison.

Three fold cross validation tested the models on different parts of
the training data. Grid search compared model settings using ROC AUC.

Missing values, encoding and scaling were handled within the training
folds to prevent data leakage.

The models were then evaluated on the separate test set.

<a id = 'CV'></a>
### Cross Validation and Tuning

The training data was divided into three groups. Each model learned
from two groups and was checked on the third, repeating until every
group had been used for checking.

Different model settings were compared using ROC AUC to choose the
best settings. The test data was kept separate until final evaluation.
![MD](model_test.png)


<a href="#ME"> Model Evaluation </a> •
## Model Evaluation and Results
The models were tested on data they had not trained on.
The main results excluded the suicidal thoughts answer.

- **Accuracy:** How often predictions were correct.
- **Precision:** How often a predicted depression label was correct.
- **Recall:** How many actual depression labels were identified.
- **F1 score:** A balance between precision and recall.
- **ROC AUC:** How well the model separated the two label groups.

Results were compared with the baseline. Confusion matrices showed
correct predictions and errors. Bootstrap intervals showed uncertainty
in the ROC AUC results.

The models predicted recorded labels, not clinical diagnoses.
![ME](model_results.png)

Both models performed better than the baseline. Random forest missed fewer depression labels than logistic regression, but incorrectly flagged slightly more records without a depression label.
Logistic regression missed 491 depression labels and incorrectly flagged 673 records without the label. Random forest missed fewer (450) but incorrectly flagged slightly more (680).
![CM](confusion_matrix.png)


Including suicidal thoughts improved both models’ performance.
Logistic regression’s test ROC AUC increased from 0.867 to 0.921,
while random forest’s increased from 0.866 to 0.920.

The main analysis excluded this answer because it may reflect
symptoms closely linked to depression. This allowed the models
to be assessed using the other factors alone.

![SI](suicidal_impact.png)


  
  <a href="#CONC"> Conclusion </a> •
## Conclusion
![Final](final_model_results.png)


Academic pressure and financial stress were associated with recorded
depression, supporting the project hypothesis.

Logistic regression and random forest performed similarly, with test
ROC AUC scores of approximately 0.867. Logistic regression was preferred
because it was simpler to explain, although random forest identified
slightly more positive labels.

Including suicidal thoughts improved performance, but the main analysis
excluded this answer because it may closely reflect the outcome.

The findings describe patterns within this dataset, not causes or
clinical diagnoses. 

Further work should test the models on independent
data, investigate performance differences between groups and confirm
data permissions before considering wider use.

