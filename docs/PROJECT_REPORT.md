# Green AI Optimizer — Project Report

## Abstract

This project provides a CPU-first application for comparing machine-learning accuracy and inference performance with estimated energy use. It uses a common MNIST workload and reports missing or short-run measurements explicitly.

## Introduction and problem statement

Model selection often emphasizes accuracy while ignoring the energy consumed by repeated inference. This project makes accuracy, latency, throughput, and estimated energy visible under a recorded workload and hardware context.

## Objectives

- Compare compact neural and classical classifiers on the same task.
- Measure inference performance independently from model training.
- Normalize valid energy estimates to 1,000 predictions.
- Evaluate supported optimizations on identical test data.
- Preserve experiment configurations and results.

## Existing and proposed systems

The baseline workflow reports accuracy and latency without energy context. The proposed application adds CodeCarbon estimates, CPU/RAM metadata, local history, and measured optimization comparisons. Measurements apply to the host executing the experiment.

## Methodology and algorithms

The application trains MLP, CNN, Logistic Regression, or Decision Tree models on an MNIST subset and evaluates a held-out subset. Classical models receive normalized flattened pixels. Dynamic INT8, ONNX Runtime optimization, ONNX INT8, and structured pruning are optional transformations whose effects are measured, not assumed.

## Experimental setup

Record processor, OS, thread count, model, dataset limits, epochs, test size, and benchmark settings. Reduce background tasks and use identical inputs when comparing versions.

## Results template

| Model/run | Test accuracy | Mean latency | Throughput | Wh / 1,000 | Estimated CO2 | Hardware |
|---|---:|---:|---:|---:|---:|---|
| [Enter measured run] | [ ] | [ ] | [ ] | [ ] | [ ] | [ ] |

Populate this table only from saved runs. No experimental results are prefilled.

## Conclusion and future scope

The application provides a repeatable starting point for CPU Green AI comparisons. Future work may add datasets, larger workloads, and persistent hosted storage. Conclusions should account for estimator limits, workload duration, and host differences.
