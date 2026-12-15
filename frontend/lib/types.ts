export const SCALE = ["very bad", "bad", "avg", "good", "great", "excellent"] as const;
export type Label = (typeof SCALE)[number];
export type Level = "High" | "Medium" | "Low";
export type Sentiment = "Positive" | "Neutral" | "Negative";

export interface Overall {
  label: Sentiment;
  confidence: number;
  margin: number;
  entropy: number;
  uncertain: boolean;
  probabilities: Record<string, number>;
}

export interface AspectResult {
  aspect: string;
  label: Label;
  score: number;
  confidence: number;
  level: Level;
  source: string;
  negated: boolean;
  mentions: number;
  implicit: boolean;
  trace: string[];
  legacy_label?: Label | null;
}

export type TokenRoleName = "plain" | "cue" | "pos" | "neg" | "flip_pos" | "flip_neg";
export interface ExplainClause {
  clause: string;
  tokens: { t: string; r: TokenRoleName }[];
}

export interface AnalyzeResponse {
  overall: Overall;
  aspects: Record<string, AspectResult>;
  explain: ExplainClause[];
  elapsed_ms: number;
}

export interface BatchAspect {
  aspect: string;
  mentions: number;
  mean_score: number;
  weighted_score: number;
  mean_confidence: number;
  implicit: number;
  negated: number;
  labels: Record<Label, number>;
}

export interface BatchRow {
  review: string;
  overall: Sentiment;
  overall_confidence: number;
  rating: number | null;
  brand: string | null;
  product: string | null;
  votes: number | null;
  aspects: Record<string, { label: Label; confidence: number; implicit: boolean }>;
}

export interface GroupSummary {
  name: string;
  reviews: number;
  positive_share: number;
  mean_rating: number | null;
  mean_price: number | null;
  scores: Record<string, number>;
}

export interface RankedGroup {
  name: string;
  score: number;
  n: number;
}

export type ColumnKey = "text" | "product" | "brand" | "rating" | "price" | "votes";

export interface BatchResponse {
  n_reviews: number;
  n_available: number;
  elapsed_s: number;
  detected: Partial<Record<ColumnKey, string>>;
  overall_counts: Record<string, number>;
  uncertain_overall: number;
  aspects: BatchAspect[];
  confidence_hist: number[];
  low_confidence: { review: string; aspect: string; label: Label; confidence: number }[];
  rating_matrix: Record<string, Record<Sentiment, number>>;
  mismatch: {
    count: number;
    rated: number;
    examples: { review: string; rating: number; predicted: Sentiment; confidence: number; votes: number }[];
  };
  brands: GroupSummary[];
  products: GroupSummary[];
  best_worst: Record<"brand" | "product", Record<string, { best: RankedGroup[]; worst: RankedGroup[] }>>;
  price_bands: {
    label: string;
    reviews: number;
    positive_share: number;
    mean_rating: number | null;
    mean_aspect_score: number | null;
  }[];
  helpful_complaints: { review: string; aspect: string; label: Label; confidence: number; votes: number }[];
  insights: string[];
  rows: BatchRow[];
  scale: Label[];
}

export interface HistoryItem {
  id: string;
  ts: number;
  review: string;
  result: AnalyzeResponse;
}
