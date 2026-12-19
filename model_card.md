# Model Card

## Model Details

This model uses a Random Forest Classifier from scikit-learn to
predict whether an individual's annual income exceeds $50,000.
The classifier consists of 100 decision trees with a maximum
depth of 15. A random state of 42 was used for reproducibility.

## Intended Use

The model is intended for educational purposes and demonstrates
how machine learning can classify income levels using demographic
and employment information. It should not be used to make financial,
employment or eligibility decisions about individuals.

## Training Data

The model was trained using the Adult Census Income dataset
provided in the starter repository. The dataset contains 32,561
records and 14 input features. A total of 26,048 records were
used for training. Categorical features were converted into
numerical values using one-hot encoding. Unknown categorical
values were retained as a separate category.

Dataset source: https://archive.ics.uci.edu/dataset/2/adult

## Evaluation Data

The remaining 6,513 records were reserved for evaluating the
model. A stratified train-test split was used to maintain similar
income class distributions across both datasets. The test data
was processed using the encoders fitted on the training data.

## Metrics

The model was evaluated using precision, recall and F1 score.
Precision measures the proportion of predicted higher-income
individuals who actually earned more than $50,000. Recall
measures the proportion of actual higher-income individuals
correctly identified. The F1 score is the harmonic mean of
precision and recall.

On the test set, the model achieved a precision of 0.7932, a recall of 0.5918, and an F1 score of 0.6779.

Performance was also evaluated across all eight categorical
features. The results for individual categories are recorded
in slice_output.txt.

## Ethical Considerations

The dataset includes sensitive demographic information such
as race and sex. Historical inequalities in income and employment
may be reflected in the model's predictions. Differences in
performance across demographic groups should be examined before
considering any practical application.

## Caveats and Recommendations

The dataset was extracted from the 1994 Census database and
may not accurately represent current economic conditions.
Some categories contain very few observations, which can make
their performance metrics unreliable. Future improvements
should include more recent data, additional fairness evaluations
and testing on independent datasets.