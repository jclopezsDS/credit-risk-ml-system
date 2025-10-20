export default function Footer() {
  return (
    <footer className="border-t border-border bg-card/50 mt-16">
      <div className="container mx-auto max-w-screen-2xl px-4 py-8">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
          <div className="space-y-3">
            <h4 className="text-sm font-semibold text-foreground">Project Overview</h4>
            <p className="text-sm text-muted-foreground">
              ML system for credit risk assessment with comprehensive feature engineering and model interpretability.
            </p>
          </div>
          <div className="space-y-3">
            <h4 className="text-sm font-semibold text-foreground">Technologies</h4>
            <ul className="space-y-1 text-sm text-muted-foreground">
              <li>Python & Scikit-learn</li>
              <li>XGBoost, Catboost & LightGBM</li>
              <li>SHAP & Feature Engineering</li>
              <li>MLflow</li>
            </ul>
          </div>
          <div className="space-y-3">
            <h4 className="text-sm font-semibold text-foreground">Model Performance</h4>
            <ul className="space-y-1 text-sm text-muted-foreground">
              <li>AUC Score: 0.785</li>
              <li>Accuracy: 89.2%</li>
              <li>Precision: 0.67</li>
              <li>Recall: 0.52</li>
            </ul>
          </div>
          <div className="space-y-3">
            <h4 className="text-sm font-semibold text-foreground">Contact</h4>
            <ul className="space-y-1 text-sm text-muted-foreground">
              <li>
                <a 
                  href="https://github.com/jclopezsDS" 
                  target="_blank" 
                  rel="noopener noreferrer"
                  className="hover:text-primary transition-colors duration-200 flex items-center gap-1"
                >
                  GitHub
                  <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                  </svg>
                </a>
              </li>
              <li>
                <a 
                  href="https://www.linkedin.com/in/juli%C3%A1n-l%C3%B3pez-82a3a432a/" 
                  target="_blank" 
                  rel="noopener noreferrer"
                  className="hover:text-primary transition-colors duration-200 flex items-center gap-1"
                >
                  LinkedIn Profile
                  <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                  </svg>
                </a>
              </li>
              <li>
                <a 
                  href="mailto:jc.lopezs@uniandes.edu.co" 
                  className="hover:text-primary transition-colors duration-200 flex items-center gap-1"
                >
                  Email Contact
                  <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M3 8l7.89 4.26a2 2 0 002.22 0L21 8M5 19h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z" />
                  </svg>
                </a>
              </li>
              <li>
                <a 
                  href="https://jclopezsds.github.io/" 
                  target="_blank" 
                  rel="noopener noreferrer"
                  className="hover:text-primary transition-colors duration-200 flex items-center gap-1"
                >
                  Portfolio Website
                  <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                  </svg>
                </a>
              </li>
              <li>
                <a 
                  href="https://www.kaggle.com/julianlopezsanchez" 
                  target="_blank" 
                  rel="noopener noreferrer"
                  className="hover:text-primary transition-colors duration-200 flex items-center gap-1"
                >
                  Kaggle Profile
                  <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 6H6a2 2 0 00-2 2v10a2 2 0 002 2h10a2 2 0 002-2v-4M14 4h6m0 0v6m0-6L10 14" />
                  </svg>
                </a>
              </li>
            </ul>
          </div>
        </div>
        <div className="border-t border-border pt-6 mt-6 text-center text-sm text-muted-foreground">
          © 2025 Home Credit Default Risk ML Portfolio. Built with modern MLOps practices.
        </div>
      </div>
    </footer>
  );
}
