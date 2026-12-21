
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
  <a href="#EDA"> EDA </a> •
  <a href="#fe"> Feature Engineering </a> •
  <a href="#models"> Building the models </a> •
  <a href="#plots"> Plotting results </a> •
  <a href="#conc"> Conclusions and recommendations</a> 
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

##UPTO HERE!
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
## Model Preparation

### Training and Test Split

A stratified split allocated 80% of records to training and 20% to
testing, keeping similar proportions of depression labels in both sets.

Training data was used for exploration, preprocessing, tuning and model
selection. Test data was kept separate for final evaluation.


### Predictor Scenarios

### Preprocessing Pipelines

## Model Development

### Models and Baseline

### Cross Validation and Tuning

#### Steps:
- First I needed to choose the proper predictors. I looked for strong correlations between variables to avoid problems with multicollinearity. 
- Also, variables that changed very little had little impact and they were therefore not included as predictors. 
- I then studied correlations between predictors. 
- I saw from the correlation matrices that `num_stores` and `stores_per_area` are highly correlated. Furthermore, both are highly correlated to the target variable `sale_dollars`. Both things also happen with `store_population_ratio` and `consumption_per_capita`.

A heatmap of correlations using `Seaborn` follows:

<p align="center">
   <img src="https://github.com/marcotav/retail-store-expansion-analysis/blob/master/hm3.png" width="400">
<p/>

To generate scatter plots for all the predictors (which provided similar information as the correlation matrices) we write:
```
g = sns.pairplot(df[cols_to_keep])
for ax in g.axes.flatten():    # from [6]
    for tick in ax.get_xticklabels(): 
        tick.set(rotation=90);
```
<p align="center">
   <img src="https://github.com/marcotav/retail-store-expansion-analysis/blob/master/output.png" width="700">
<p/>


<a id = 'models'></a>
## Building the models

Using `scikit-learn` and `statsmodels`, I built the necessary models and valuated their fit. For that I generated all combinations of useful relevant features using the `itertools` module. 

Preparing training and test sets:
```
# choose candidate features
features = ['num_stores','population', 'store_population_ratio', \
 'consumption_per_capita',  'stores_per_area', u'per_capita_income']
# defining the predictors and the target
X,y = df_final[features], df_final['sale_dollars']
# train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.3)
```
I now generate combinations of features:

```
combs = []
for num in range(1,len(features)+1):
    combs.append([i[0] for i in list(itertools.combinations(features, num))])
```

I then instantiated the models and tested them. The code below makes a list of `r2` combinations and finds the best predictors using `itemgetter`:
```
lr = linear_model.LinearRegression(normalize=True)
ridge = linear_model.RidgeCV(cv=5)
lasso = linear_model.LassoCV(cv=5)
models = [lr,lasso,ridge]
r2_comb_lst = []
for comb in combs:        
    for m in models:
        model = m.fit(X_train[comb],y_train)
        r2 = m.score(X_test[comb], y_test)
        r2_comb_lst.append([round(r2,3),comb,str(model).split('(')[0]])
        
r2_comb_lst.sort(key=operator.itemgetter(1))
```
The best predictors were obtained via:
```
r2_comb_lst[-1][1]
```
Dropping highly correlated predictors I redefined `X` and `y` and built a Ridge model:
```
X ,y = df_final[features], df_final['sale_dollars']
ridge = linear_model.RidgeCV(cv=5)
model = ridge.fit(X,y)
```

<a id = 'plots'></a>
## Plotting results

I then plotted the predictions versus the true value:

<p align="center">
   <img src="https://github.com/marcotav/retail-store-expansion-analysis/blob/master/test.jpg" width="500">
<p/>

<a id = 'conc'></a>
## Conclusions and recommendations:




