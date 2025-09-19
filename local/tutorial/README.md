# SpecForge Deep Dive Tutorial

This directory contains comprehensive documentation and tutorials to help you become an expert in SpecForge's online and offline training pathways for speculative decoding models.

## Contents

1. **[Architecture Overview](./01_architecture_overview.md)** - High-level system architecture and components
2. **[Online Training Pathway](./02_online_training.md)** - Online training flow, architecture, and code walkthrough
3. **[Offline Training Pathway](./03_offline_training.md)** - Offline training flow, architecture, and code walkthrough
4. **[Data Processing Pipeline](./04_data_processing.md)** - Data preparation and preprocessing details
5. **[Model Components](./05_model_components.md)** - Eagle3 draft model and target model architecture
6. **[Training Algorithms](./06_training_algorithms.md)** - Test-Time Training (TTT) and loss functions
7. **[Code Navigation Guide](./07_code_navigation.md)** - File-by-file code exploration with line references

## Quick Start

If you're new to SpecForge, start with the [Architecture Overview](./01_architecture_overview.md) to understand the big picture, then dive into either the [Online Training](./02_online_training.md) or [Offline Training](./03_offline_training.md) pathway depending on your use case.

## About SpecForge

SpecForge is a framework for training speculative decoding models that are directly compatible with SGLang serving. It provides both online and offline training capabilities with distributed training support via FSDP and tensor parallelism.