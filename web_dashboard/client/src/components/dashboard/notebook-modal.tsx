import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { notebookMapping } from "@/lib/data";

interface NotebookModalProps {
  isOpen: boolean;
  notebookId: string | null;
  onClose: () => void;
}

export default function NotebookModal({ isOpen, notebookId, onClose }: NotebookModalProps) {
  const notebookData = notebookId ? notebookMapping[notebookId as keyof typeof notebookMapping] : null;
  const title = notebookData?.title || 'Notebook Viewer';
  

  return (
    <Dialog open={isOpen} onOpenChange={(open) => { if (!open) onClose(); }}>
      <DialogContent className="max-w-6xl max-h-[90vh] flex flex-col" data-testid="modal-notebook">
        <DialogHeader>
          <DialogTitle className="text-lg font-semibold text-foreground" data-testid="text-modal-title">
            {title}
          </DialogTitle>
          <p className="text-sm text-muted-foreground">Technical analysis and implementation details</p>
        </DialogHeader>
        <div className="flex-1 overflow-auto">
          <iframe
            className="w-full h-full min-h-[600px]"
            frameBorder="0"
            src={notebookData?.src || ''}
            data-testid="iframe-notebook-content"
            sandbox="allow-same-origin allow-scripts allow-forms"
          />
        </div>
      </DialogContent>
    </Dialog>
  );
}
