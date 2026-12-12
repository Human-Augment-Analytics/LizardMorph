import type { CardResult } from "../services/CardReader";
import type { Point } from "../models/Point";
import type { ImageSet } from "../models/ImageSet";
import type { BoundingBox } from "./AnnotationsData";
import type { ReviewStatus } from "./UploadHistoryItem";

export interface ProcessedImage {
  name: string;
  sourceName?: string;
  card?: CardResult;
  extractedId?: string;
  extractedIdConfidence?: number;
  model_provenance?: Record<string, unknown>;
  coords: Point[];
  originalCoords: Point[];
  imageSets: ImageSet;
  timestamp: string;
  boundingBoxes?: BoundingBox[];
  reviewStatus?: ReviewStatus;
}
