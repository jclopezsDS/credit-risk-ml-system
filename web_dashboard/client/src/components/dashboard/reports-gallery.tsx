import { FileText, Search, Wrench, Brain, CheckCircle, Layers, Lightbulb, Target, Filter, Settings, Cloud, Database, ExternalLink } from "lucide-react";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { notebookMapping } from "@/lib/data";

const notebooks = [
  {
    id: '01_initial_data_exploration',
    title: '01. Initial Data Exploration',
    description: 'Comprehensive analysis of dataset structure, missing values, and basic statistics.',
    icon: Search
  },
  {
    id: '02_data_optimization',
    title: '02. Data Optimization',
    description: 'Data preprocessing and optimization techniques for improved model performance.',
    icon: Wrench
  },
  {
    id: '03_exploratory_data_analysis',
    title: '03. Exploratory Data Analysis',
    description: 'In-depth statistical analysis and visualization of dataset patterns.',
    icon: Brain
  },
  {
    id: '04_raw_data_cleaning',
    title: '04. Raw Data Cleaning & Imputation',
    description: 'Data cleaning strategies and missing value imputation techniques.',
    icon: CheckCircle
  },
  {
    id: '05_feature_engineering',
    title: '05. Feature Engineering',
    description: 'Advanced feature creation, transformations, and dimensionality reduction techniques.',
    icon: Layers
  },
  {
    id: '06_imputation_after_fe',
    title: '06. Imputation After Feature Engineering',
    description: 'Post-feature engineering imputation and data validation strategies.',
    icon: Database
  },
  {
    id: '07_unsupervised_fe',
    title: '07. Unsupervised Feature Engineering',
    description: 'Unsupervised learning techniques for automated feature discovery.',
    icon: Lightbulb
  },
  {
    id: '08_01_feature_selection',
    title: '08.01. Feature Selection Part 1',
    description: 'Statistical and filter-based feature selection methods.',
    icon: Filter
  },
  {
    id: '08_02_feature_selection',
    title: '08.02. Feature Selection Part 2',
    description: 'Wrapper and embedded feature selection techniques.',
    icon: Target
  },
  {
    id: '09_hyperparameter_optimization',
    title: '09. Hyperparameter Optimization',
    description: 'Bayesian optimization and grid search for optimal model parameters.',
    icon: Settings
  },
  {
    id: '10_mlops',
    title: '10. MLOps & Deployment',
    description: 'Model deployment, monitoring, and production pipeline implementation.',
    icon: Cloud
  }
];

interface ReportsGalleryProps {
  onNotebookClick?: (notebookId: string) => void;
}

export default function ReportsGallery({ onNotebookClick }: ReportsGalleryProps) {
  return (
    <Card className="bg-card rounded-xl border border-border" data-testid="card-reports-gallery">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <div>
          <h2 className="text-xl font-semibold text-foreground" data-testid="text-reports-title">
            Technical Reports
          </h2>
          <p className="text-sm text-muted-foreground">Comprehensive analysis and model development notebooks</p>
        </div>
        <div className="bg-accent rounded-lg p-2">
          <FileText className="w-5 h-5 text-accent-foreground" />
        </div>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {notebooks.map((notebook) => {
            const IconComponent = notebook.icon;
            return (
              <div
                key={notebook.id}
                className="border border-border rounded-lg p-4 hover:shadow-md transition-shadow cursor-pointer"
                onClick={() => onNotebookClick?.(notebook.id)}
                data-testid={`card-notebook-${notebook.id}`}
              >
                <div className="flex items-center space-x-3 mb-3">
                  <div className="w-8 h-8 bg-primary/10 rounded-lg flex items-center justify-center">
                    <IconComponent className="w-4 h-4 text-primary" />
                  </div>
                  <h3 className="font-medium text-foreground">{notebook.title}</h3>
                </div>
                <p className="text-sm text-muted-foreground mb-3">{notebook.description}</p>
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span>Jupyter Notebook</span>
                  <ExternalLink className="w-3 h-3" />
                </div>
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}
