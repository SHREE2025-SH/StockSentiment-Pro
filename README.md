---
title: StockSentiment-Pro
emoji: 📈
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.35.0
app_file: app.py
pinned: false
---

# StockSentiment-Pro

**Production-grade real-time stock sentiment analysis system.**

[![Live Demo](https://img.shields.io/badge/Demo-Live%20on%20HuggingFace-blue.svg)](https://huggingface.co/spaces/YOUR_HF_USERNAME/StockSentiment-Pro)

Multi-model ensemble (FinBERT + Bi-LSTM + XGBoost) fused over live Kafka streams.

## 📸 Dashboard Preview

> *[Replace this block with your own screenshot when ready: `![Dashboard Screenshot](assets/dashboard.png)`]*
> For now, the dashboard provides a modern UI showing live streaming telemetry, confidence bands, anomaly detection, and directional sentiment gauges.

## 🚀 Architecture

```mermaid
graph TD
    %% Ingestion
    subgraph Data Sources
        N[News/Social] --> K_N[Kafka: sentiment-topic]
        P[Market Prices] --> K_P[Kafka: prices-topic]
    end

    %% Processing
    subgraph Multi-Modal Inference
        K_N --> FinBERT[FinBERT Sequence Classifier]
        K_P --> LSTM[Bi-LSTM Time-Series]
        K_P --> XGB[XGBoost Classifier]
        
        FinBERT --> Fuser[Attention Fusion Component]
        LSTM --> Fuser
        XGB --> Fuser
    end

    %% Storage
    subgraph Storage Layer
        Fuser --> Influx[(InfluxDB\nSignals)]
        Fuser --> Postgres[(PostgreSQL\nMeta)]
        Fuser --> Redis[(Redis\nLive Cache)]
    end

    %% API & Dash
    subgraph Presentation Layer
        Influx --> API[FastAPI Backend]
        Redis --> API
        API --> UX[Streamlit Dashboard]
        API --> Prom[Prometheus Metrics]
    end
```

## 📊 Impact & Performance Metrics (Example Targets)
- **Pipeline Latency**: Sub-100ms end-to-end inference (after Kafka ingestion)
- **Throughput**: Processes >300 aggregate ticks/sec concurrently globally
- **Model Efficacy**: Fuses outputs using self-attention weights rather than simple averaging
- **Reliability**: 90/90 Unit tests passing (Pytest + Asyncio Pipeline Simulation)

## Tech Stack
Kafka · FinBERT · Bi-LSTM · XGBoost · InfluxDB · PostgreSQL · Redis · FastAPI · Streamlit · Prometheus · Docker

## Signal: [-1.0 bearish → +1.0 bullish]

Built by **Spandan Das** | [GitHub](https://github.com/SHREE2025-SH)
