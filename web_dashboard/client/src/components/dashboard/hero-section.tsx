import { modelInfo } from "@/lib/data";

export default function HeroSection() {
  return (
    <div className="gradient-bg rounded-xl p-8 text-primary-foreground">
      <div className="max-w-3xl">
        <h1 className="text-4xl font-bold mb-4" data-testid="text-hero-title">
          Home Credit Default Risk Prediction
        </h1>
        <p className="text-lg opacity-90 mb-6" data-testid="text-hero-description">
          Machine learning system for credit risk assessment using ensemble methods and feature engineering.
          Deployed model achieves 89.2% accuracy with comprehensive SHAP interpretability.
        </p>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <div className="bg-primary-foreground/10 backdrop-blur rounded-lg p-4" data-testid="card-metric-accuracy">
            <div className="text-2xl font-bold">89.2%</div>
            <div className="text-sm opacity-90">Model Accuracy</div>
          </div>
          <div className="bg-primary-foreground/10 backdrop-blur rounded-lg p-4" data-testid="card-metric-features">
            <div className="text-2xl font-bold">{modelInfo.n_features}</div>
            <div className="text-sm opacity-90">Features Used</div>
          </div>
          <div className="bg-primary-foreground/10 backdrop-blur rounded-lg p-4" data-testid="card-metric-samples">
            <div className="text-2xl font-bold">307,511</div>
            <div className="text-sm opacity-90">Training Samples</div>
          </div>
          <div className="bg-primary-foreground/10 backdrop-blur rounded-lg p-4" data-testid="card-metric-auc">
            <div className="text-2xl font-bold">0.785</div>
            <div className="text-sm opacity-90">AUC Score</div>
          </div>
        </div>
      </div>
    </div>
  );
}
