import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data_processing import load_dataset
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import xgboost as xgb

import mlflow


mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment("AAAAAAA")
mlflow.xgboost.autolog()

print('Tracking URI: ', mlflow.get_tracking_uri())
print('Active Experiment', mlflow.get_experiment_by_name('AAAAAAA'))

def get_train_test():
    dataset = load_dataset()
    dataset = dataset.sort_values('qid')
    y_labels = dataset['target']

    sss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(sss.split(dataset, y_labels, groups=dataset['qid']))

    train_set = dataset.iloc[train_idx]
    test_set = dataset.iloc[test_idx]

    return train_set, test_set


train_set, test_set = get_train_test()

train_set, test_set = train_set.sort_values('qid'), test_set.sort_values('qid')
train_qid, test_qid = train_set['qid'], test_set['qid']

X_train, y_train = train_set.drop(columns=['target', 'qid']), train_set['target']
X_test, y_test = test_set.drop(columns=['target', 'qid']), test_set['target']


cat_vectorizer = TfidfVectorizer(
    lowercase=True,
    min_df=5
)
offer_text_vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    min_df=10,
    max_df=0.8,
    sublinear_tf=True
)


column_transformer = ColumnTransformer(
    [('top_3_categories', cat_vectorizer, 'top_3_categories'), ('offer_text', offer_text_vectorizer, 'offer_text')]#,
)
X_train = column_transformer.fit_transform(X_train)
X_test = column_transformer.transform(X_test)

params = {'objective':'rank:map', 'eval_metric':'map@100'}

with mlflow.start_run(run_name='XGBRanker'):
    ranker = xgb.XGBRanker(objective='rank:map', eval_metric='map@100')

    _, group_train = np.unique(train_qid, return_counts=True)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtrain.set_group(group_train)
    ranker.fit(X_train, y_train, qid=train_qid)
    cv = xgb.cv(params=params,
                dtrain=dtrain,
                num_boost_round=100,
                nfold=5)
    print(cv)
