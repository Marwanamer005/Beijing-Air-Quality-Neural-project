"""Beijing PM2.5 forecasting (AIE231 course project).

Modules
-------
data      loading, cleaning, splitting, feature encoding, scaling, windows
models    baselines (persistence, Ridge) and the recurrent networks
train     tf.data pipeline, one training run, experiment log, GradientTape step
evaluate  metrics, EPA confusion matrix, failure categories, reproduce the test table
predict   inference on 24 raw hourly rows (used by the Streamlit demo)
"""
