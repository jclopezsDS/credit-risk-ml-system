# Home Credit Default Risk - ML Portfolio Dashboard

This is the web dashboard component of the Home Credit Default Risk prediction project, providing an interactive visualization of the machine learning models, features, and results.

## Overview

This dashboard presents the results of a machine learning project for Home Credit Default Risk prediction. It showcases key model metrics, feature importance, class balance, and provides access to the complete analysis notebooks.

## Project Structure

This web dashboard is part of a larger machine learning project with the following structure:

```
julopez-DS.v2.5.3.4.1/
├── notebooks/                       # Jupyter notebooks with analysis
│   ├── 01_initial_data_exploration.ipynb
│   ├── 02_data_optimization.ipynb
│   ├── ...
│   └── 10_mlops.ipynb
├── data/                            # Raw data files
├── data_cleaned/                    # Cleaned data
├── data_optimized/                  # Optimized data
├── data_engineered/                 # Feature engineered data
├── data_imputed_advanced/           # Imputed data
├── data_unsupervised/               # Unsupervised learning features
├── data_selected_features_01/       # Feature selection (first iteration)
├── data_selected_features_02/       # Feature selection (second iteration)
├── models/                          # Saved model files
├── explanations/                    # Model explanations and metadata
│   ├── class_balance_stratified.json
│   ├── feature_importance_stratified.json
│   ├── feature_statistics_stratified.json
│   └── model_info_stratified.json
├── web_dashboard/                   # This web dashboard (current directory)
│   ├── client/                      # Frontend React application
│   ├── attached_assets/             # HTML notebooks and JSON data
│   └── ...
├── src/                             # Source code for the ML pipeline
│   ├── data/                        # Data processing modules
│   ├── features/                    # Feature engineering modules
│   ├── models/                      # Model training and evaluation
│   ├── monitoring/                  # Model monitoring
│   ├── utils/                       # Utility functions
│   └── visualization/               # Visualization utilities
├── drift_monitoring/                # Model drift monitoring
└── mlruns/                          # MLflow tracking
```

## Dashboard Features

- **Interactive Model Metrics**: View key performance indicators like accuracy, AUC, and feature count
- **Class Balance Visualization**: See the distribution of target classes in the dataset
- **Feature Importance Analysis**: Explore the most influential features based on SHAP values
- **Feature Statistics**: Detailed statistics for the top features
- **Notebook Gallery**: Access to all analysis notebooks showing the complete model development process

## Technologies Used

- **Frontend**: React, TypeScript, Vite, TailwindCSS
- **Visualization**: Recharts
- **State Management**: React Query
- **UI Components**: Radix UI

## Local Development

### Requirements

- Node.js (v16 or higher)
- npm (v7 or higher)

### Installation

```bash
cd web_dashboard
npm install
```

### Development Server

```bash
npm run dev
```

The application will be available at `http://localhost:5173`

### Production Build

```bash
npm run build
```

The compiled files will be generated in the `dist/` directory.

## Deployment

This dashboard is deployed using Firebase Hosting.

### Firebase Deployment Steps

1. Install Firebase CLI globally (if not already installed):
   ```bash
   npm install -g firebase-tools
   ```

2. Login to Firebase:
   ```bash
   firebase login
   ```

3. Initialize Firebase in the project (run this once):
   ```bash
   firebase init hosting
   ```
   - Select your Firebase project
   - Specify `dist` as your public directory
   - Configure as a single-page app: Yes

4. Build the project:
   ```bash
   npm run build
   ```

5. Deploy to Firebase:
   ```bash
   firebase deploy --only hosting
   ```

## Related Resources

- [Live Dashboard](https://home-credit-dashboard.web.app/)
- [Project Documentation](https://github.com/TuringCollegeSubmissions/julopez-DS.v2.5.3.4.1)

## Author

- Julian Camilo López (@jclopezsDS)

## License

MIT