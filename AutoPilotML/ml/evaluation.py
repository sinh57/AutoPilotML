from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_squared_log_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import numpy as np
import pandas as pd


class CustomEvaluation:

    def __init__(self, y_test, y_preds, n_train_cols=0, category=None):

        self.y_test = y_test
        self.y_preds = y_preds
        self.category = category
        self.n_train_cols = n_train_cols

    def evaluate(self):

        # =========================================================
        # REGRESSION EVALUATION
        # =========================================================
        if self.category == "regression":

            metrics = [
                'MAE',
                'MSE',
                'RMSE',
                'RMSLE',
                'R2',
                'Adjusted_R2'
            ]

            results = pd.DataFrame(
                index=metrics,
                columns=self.y_preds.keys()
            )

            for model_name, y_pred in self.y_preds.items():

                # ---------------- BASIC METRICS ----------------
                mae = mean_absolute_error(self.y_test, y_pred)

                mse = mean_squared_error(self.y_test, y_pred)

                rmse = np.sqrt(mse)

                # ---------------- RMSLE ----------------
                try:
                    rmsle = np.sqrt(
                        mean_squared_log_error(
                            self.y_test,
                            y_pred
                        )
                    )
                except ValueError:
                    rmsle = "Not Applicable"

                # ---------------- R2 ----------------
                r2 = r2_score(self.y_test, y_pred)

                # ---------------- ADJUSTED R2 ----------------
                n = len(self.y_test)
                k = self.n_train_cols

                if n > k + 1:
                    adjusted_r2 = (
                        1 - (1 - r2) * (n - 1) / (n - k - 1)
                    )
                else:
                    adjusted_r2 = "Not Applicable"

                # ---------------- STORE RESULTS ----------------
                results.loc['MAE', model_name] = mae
                results.loc['MSE', model_name] = mse
                results.loc['RMSE', model_name] = rmse
                results.loc['RMSLE', model_name] = rmsle
                results.loc['R2', model_name] = r2
                results.loc['Adjusted_R2', model_name] = adjusted_r2

            # Transpose for cleaner display
            results = results.transpose()

            results.index = results.index.set_names(
                ['Model Name']
            )

            return results

        # =========================================================
        # CLASSIFICATION EVALUATION
        # =========================================================
        elif self.category == "classification":

            metrics = [
                'Accuracy',
                'Precision',
                'Recall',
                'F1'
            ]

            results = pd.DataFrame(
                index=metrics,
                columns=self.y_preds.keys()
            )

            for model_name, y_pred in self.y_preds.items():

                accuracy = accuracy_score(
                    self.y_test,
                    y_pred
                )

                precision = precision_score(
                    self.y_test,
                    y_pred,
                    average='macro'
                )

                recall = recall_score(
                    self.y_test,
                    y_pred,
                    average='macro'
                )

                f1 = f1_score(
                    self.y_test,
                    y_pred,
                    average='macro'
                )

                # ---------------- STORE RESULTS ----------------
                results.loc['Accuracy', model_name] = accuracy
                results.loc['Precision', model_name] = precision
                results.loc['Recall', model_name] = recall
                results.loc['F1', model_name] = f1

            # Transpose for cleaner display
            results = results.transpose()

            results.index = results.index.set_names(
                ['Model Name']
            )

            return results