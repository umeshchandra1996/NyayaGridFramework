# NyayaGridFramework
An AI-powered legal research assistant for Indian Supreme Court judgments using RAG and MLOps.

## Overview

NyayaGridFramework is designed to streamline legal research by leveraging Retrieval-Augmented Generation (RAG) techniques and MLOps principles. It provides quick access to relevant information from a vast database of Indian Supreme Court judgments, enhanced by AI-driven insights.

## Features

-   **Intelligent Search:** Uses advanced NLP models to understand complex legal queries.
-   **RAG Implementation:** Combines retrieval-based methods with generative models for accurate and context-aware answers.
-   **Comprehensive Database:** Includes a wide range of Indian Supreme Court judgments.
-   **MLOps Pipeline:** Ensures continuous improvement and efficient deployment of models.
-   **User-Friendly Interface:** Provides an intuitive way to interact with the research tool.

## Getting Started

### Prerequisites

-   Python 3.8+
-   [Poetry](https://python-poetry.org/) for dependency management
-   A modern web browser

### Installation

1.  Clone the repository:

    ```bash
    git clone [repository_url]
    cd NyayaGridFramework
    ```

2.  Install dependencies using Poetry:

    ```bash
    poetry install
    ```

3.  Set up the environment variables:

    ```bash
    cp .env.example .env
    # Update .env with your specific settings
    ```

### Usage

1.  Start the application:

    To run the Streamlit application, use the following command:
    ```bash
    streamlit run main.py
    ```

2.  Open your web browser and navigate to `http://localhost:8000`.

## Contributing

Contributions are welcome! Please read the [contributing guidelines](CONTRIBUTING.md) before submitting a pull request.

## License

[MIT](LICENSE)
