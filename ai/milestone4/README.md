# 🤖 Master Architect: Autonomous Research System

This repository hosts a production-grade **Autonomous Research Agent** (Milestone 4). The system is designed using a multi-agent "Master Architect" pattern to perform deep research, structured planning, and professional report synthesis.

## 🚀 Key Features

- **Master Architect Orchestration**: A sophisticated graph-based flow (`planner` -> `orchestrator` -> `finalizer`) that ensures precision in every research step.
- **Precision Tracing**: Integrated with **LangSmith** for high-granularity observability, featuring nested delegation traces and modular step tracking.
- **Sequential Research Logic**: Implements a mandatory `search -> todo -> summarization` sequence to guarantee authoritative results.
- **Automated Evaluation System**: A built-in testing suite (`run_experiment.py`) that executes research tasks and scores them for "Correctness" using LLM-based grading.
- **Persistent Memory**: Uses a Virtual File System to store shared findings, raw research notes, and final markdown reports.

---

## 🏗️ Architecture: The "Why" Behind the Design

### 1. Why explicit Nodes (`planner`, `orchestrator`, `finalizer`)?
Modularizing the core logic into distinct LangGraph nodes allows for:
- **Control**: The `planner` focus strictly on strategy, while the `orchestrator` handles real-time execution.
- **Observability**: Each phase is a distinct span in LangSmith, making it easy to identify exactly where a research loop might be stalling.

### 2. Why Precision Trace Alignment?
We aligned the internal code hierarchy with LangSmith visual traces (using the `Delegate_task` wrapper) because:
- **Auditability**: In production, stakeholders need to see not just the result, but the exact chain of delegation.
- **Debugging**: Nested traces allow developers to drill down into sub-agent failures without losing the context of the parent orchestration step.

### 3. Why Automated Evaluation (`milestone4-dataset`)?
Relying on manual checks for agent performance is not scalable. We implemented an evaluation framework because:
- **Reliability**: Running experiments across a diverse dataset ensures the agent maintains high "Correctness" scores as prompts or models evolve.
- **Feedback Loops**: Automated scoring allows the system to sync performance data back to LangSmith for continuous improvement.

---

## 🛠️ Usage

### 1. Main Execution
To start the interactive research agent:
```bash
python main_agent.py
```

### 2. Evaluation & Experiments
To initialize the evaluation dataset:
```bash
python create_dataset.py
```
To run the automated research experiments and score performance:
```bash
python run_experiment.py
```

---

## 📄 Project Structure
- `main_agent.py`: The core Master Architect orchestration engine.
- `registry.py`: Dynamic mapping for sub-agent allocation.
- `create_dataset.py`: Setup script for LangSmith evaluation examples.
- `run_experiment.py`: Automated experiment runner with "Correctness" grading.
- `final_report.md`: The output of the latest research task.
- `evaluation_results.txt`: The automated rubric score for the latest task.

---
*Developed for the AI-ML Virtual Internship | Advanced Agentic AI Track*
