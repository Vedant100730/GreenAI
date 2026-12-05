# Seminar presentation outline

1. **Title:** Green AI Optimizer — Measuring and Reducing Energy Consumption of AI Models.
2. **Problem:** Accuracy alone does not describe deployment cost.
3. **Objectives:** Compare task-matched accuracy, latency, throughput, and estimated energy.
4. **Technology:** Python, Streamlit, PyTorch, scikit-learn, CodeCarbon, psutil, SQLite, ONNX Runtime.
5. **Architecture:** Dashboard → MNIST → benchmark/energy monitor → SQLite and exports.
6. **Models:** MLP and CNN plus Logistic Regression and Decision Tree on one MNIST split.
7. **Methodology:** Warm-up, repeated inference, labeled accuracy, host metadata, energy normalization.
8. **Optimization:** Dynamic INT8, ONNX Runtime, ONNX INT8, optional structured pruning; reuse the same inputs.
9. **Results:** Insert actual saved experiment results here; no demonstration values are presented as findings.
10. **Limitations:** CodeCarbon estimates, sampling uncertainty, CPU/background variation, ephemeral cloud storage.
11. **Conclusion:** Choose a model meeting the accuracy target with measured comparable energy.
