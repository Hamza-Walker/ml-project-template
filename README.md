# ML Project Template

A standardized template for machine learning projects with Python, designed for use with Neovim and modern ML workflows.

## Project Structure

```
ml-project-template/
├── README.md              # Project documentation
├── requirements.txt       # Python dependencies
├── setup.py              # Package installation
├── .env                  # Environment variables (not tracked)
├── .gitignore            # Git ignore rules
├── 
├── src/                  # Source code
│   └── ml_project/       # Main package
│       ├── __init__.py
│       ├── data/         # Data processing modules
│       ├── features/     # Feature engineering
│       ├── models/       # Model definitions
│       ├── training/     # Training scripts
│       └── utils/        # Utility functions
├── 
├── data/                 # Data files (not tracked in git)
│   ├── raw/              # Raw, immutable data
│   ├── processed/        # Processed data
│   └── external/         # External data sources
├── 
├── notebooks/            # Jupyter notebooks for exploration
├── tests/                # Unit tests
├── docs/                 # Documentation
├── config/               # Configuration files
├── logs/                 # Log files
└── models/               # Trained models (not tracked)
```

## Setup

1. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install -e .  # Install project in development mode
   ```

3. **Environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

## Usage

### Development with Neovim

This project is optimized for Neovim with:
- **Pyright LSP** for intelligent code completion
- **Treesitter** for syntax highlighting
- **Debugging support** with nvim-dap
- **Jupyter integration** with molten-nvim

### Running Code

```bash
# Run main training pipeline
python -m src.ml_project.training.train

# Run data processing
python -m src.ml_project.data.preprocess

# Run tests
pytest tests/

# Start Jupyter notebook
jupyter notebook notebooks/
```

## ML Workflow

1. **Data Collection** → `data/raw/`
2. **Data Exploration** → `notebooks/exploratory_analysis.ipynb`
3. **Data Processing** → `src/ml_project/data/`
4. **Feature Engineering** → `src/ml_project/features/`
5. **Model Development** → `src/ml_project/models/`
6. **Training** → `src/ml_project/training/`
7. **Evaluation** → `notebooks/model_evaluation.ipynb`
8. **Deployment** → `src/ml_project/api/` or `scripts/`

## Contributing

1. Create a new branch for your feature
2. Write tests for new functionality
3. Update documentation as needed
4. Submit a pull request

## License

MIT License
