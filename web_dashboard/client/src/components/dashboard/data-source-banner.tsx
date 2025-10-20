import { ExternalLink } from "lucide-react";

export default function DataSourceBanner() {
  return (
    <div className="bg-muted rounded-lg p-6">
      <div className="flex items-center gap-2 mb-1">
        <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="text-primary">
          <circle cx="12" cy="12" r="10" />
          <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
          <path d="M12 17h.01" />
        </svg>
        <h2 className="text-xl font-semibold" data-testid="text-datasource-title">
          Data Source & Methodology
        </h2>
      </div>
      <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <p className="text-muted-foreground" data-testid="text-datasource-description">
          This dashboard presents results from the <a href="https://www.kaggle.com/c/home-credit-default-risk" target="_blank" rel="noopener noreferrer" className="text-primary hover:underline">Home Credit Default Risk Competition</a>. All visualizations show predictions on test data.
        </p>
        <a 
          href="https://github.com/yourusername/home-credit-default-risk" 
          target="_blank" 
          rel="noopener noreferrer" 
          className="flex items-center gap-1 text-primary hover:underline"
          data-testid="link-technical-reports"
        >
          View complete ML pipeline in Technical Reports <ExternalLink size={16} />
        </a>
      </div>
    </div>
  );
}
