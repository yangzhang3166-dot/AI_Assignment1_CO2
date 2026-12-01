# Five-fold cross-validation excerpt

This excerpt from `training_and_optimisation.py` evaluates one classifier configuration across five folds. Each fold trains a fresh classifier and scaler using its training subset. The function uses the imports and helper functions from the full training script.

```python
def cross_validate(name, parameters, raw, labels, folds):
    """Fit a new scaler and classifier inside each of the same five folds."""
    scores, convergence_warnings = [], 0
    started = perf_counter()
    for train_index, valid_index in folds:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            bundle = fit_model(raw[train_index], labels[train_index],
                               make_classifier(name, parameters))
        convergence_warnings += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        predictions = predict_model(bundle, raw[valid_index])
        scores.append(evaluate(labels[valid_index], predictions))
    result = {"parameters": json.dumps(parameters, sort_keys=True),
              "cv_seconds": perf_counter() - started,
              "convergence_warnings": convergence_warnings}
    for metric in scores[0]:
        values = [score[metric] for score in scores]
        result[f"cv_{metric}"] = float(np.mean(values))
        result[f"std_{metric}"] = float(np.std(values))
    return result
```
