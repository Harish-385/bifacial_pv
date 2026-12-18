import { AlertCircle } from "lucide-react";

export function LoadingState({ message = "Loading data from API..." }: { message?: string }) {
  return (
    <div className="state-box" role="status" aria-live="polite">
      <div className="spinner" />
      <div>{message}</div>
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="state-box error" role="alert">
      <AlertCircle size={26} />
      <div style={{ fontWeight: 600 }}>Unable to load data</div>
      <div style={{ fontSize: "0.88rem", maxWidth: 520 }}>{message}</div>
      {onRetry && (
        <button type="button" className="btn" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}
