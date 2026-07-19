
# First we load the dataset
# We need to define our data and target. In this case we will build a classification model

import pandas as pd

# Load the dataset while handling missing values marked as '?'
ames_housing = pd.read_csv("../datasets/house_prices.csv", na_values='?')

# Separate features and target variable, and binarize the target at $200,000
target_name = "SalePrice"
data, target = ames_housing.drop(columns=target_name), ames_housing[target_name]
target = (target > 200_000).astype(int)

# We inspect the "head" of the dataframe

data.head()

# We can cherry-pick some features and only retain this subset of data

numeric_features = ['LotArea', 'FullBath', 'HalfBath']
categorical_features = ['Neighborhood', 'HouseStyle']
data = data[numeric_features + categorical_features]

# ==========================================
# Then we create the pipeline
# The first step is to define the preprocessing steps
# ==========================================
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Define preprocessing pipeline for numeric data (imputation + scaling)
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Define preprocessing step for categorical data (one-hot encoding)
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# ==========================================
# The next step is to apply the transformations using ColumnTransformer
# ==========================================
from sklearn.compose import ColumnTransformer

# Combine numeric and categorical transformers into a single preprocessor
preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# ==========================================
# Then we define the model and join the steps in order
# ==========================================
from sklearn.linear_model import LogisticRegression

# Construct the full pipeline including preprocessing and the classifier
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression())
])

# ==========================================
# Let's visualize it!
# ==========================================
from sklearn import set_config

# Configure scikit-learn to display the pipeline structure as a diagram
set_config(display='diagram')
model

# ==========================================
# Finally we score the model
# ==========================================
from sklearn.model_selection import cross_validate

# Perform 5-fold cross-validation and print the mean accuracy
cv_results = cross_validate(model, data, target, cv=5)
scores = cv_results["test_score"]
print("The mean cross-validation accuracy is: "
      f"{scores.mean():.3f} +/- {scores.std():.3f}")


