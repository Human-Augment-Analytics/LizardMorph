import type { CardResult } from "./CardReader";
import JSZip from "jszip";
import type { Point } from "../models/Point";
import { ApiService } from "./ApiService";
import type { Measurement } from "../models/Measurement";
import type { ScaleSettings } from "../models/ScaleSettings";
import { getApiUrl } from "./config";

function escapeCsvField(value: string | number): string {
  const text = String(value);
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export class ExportService {
  static baseName(imageName: string): string {
    const fileName = imageName.replace(/^.*[\\/]/, "");
    const lastDot = fileName.lastIndexOf(".");
    return lastDot > 0 ? fileName.slice(0, lastDot) : fileName;
  }

  static createTpsContent(coords: Point[], imageName: string): string {
    let tpsContent = `LM=${coords.length}\n`;
    coords.forEach(point => {
      tpsContent += `${point.x} ${point.y}\n`;
    });
    tpsContent += `IMAGE=${this.baseName(imageName)}`;
    return tpsContent;
  }

  static createCsvContent(
    measurements: Measurement[],
    scaleSettings: ScaleSettings,
    images: Array<{ name: string; coords: Point[]; reviewStatus?: string }>
  ): string {
    const includeReview = images.some(image => image.reviewStatus !== undefined);
    let csvContent = `Measurement,Image,${includeReview ? "Review Status," : ""}Point A,Point B,Distance,Units\n`;

    images.forEach((image) => {
      // Generate all pairwise combinations of landmarks
      const coords = image.coords;
      for (let i = 0; i < coords.length; i++) {
        for (let j = i + 1; j < coords.length; j++) {
          const pointA = coords[i];
          const pointB = coords[j];
          
          if (pointA && pointB) {
            const distance = this.calculateDistance(
              pointA,
              pointB,
              scaleSettings,
              coords
            );
            // Check if there's a custom label for this measurement
            const customMeasurement = measurements.find(
              (m) => (m.pointAId === pointA.id && m.pointBId === pointB.id) ||
                (m.pointAId === pointB.id && m.pointBId === pointA.id)
            );
            const label = customMeasurement?.label || `Landmark ${pointA.id + 1}-${pointB.id + 1}`;
            csvContent += [
              label,
              image.name,
              ...(includeReview ? [image.reviewStatus ?? "unreviewed"] : []),
              pointA.id + 1,
              pointB.id + 1,
              distance === null || Number.isNaN(distance) ? "N/A" : distance.toFixed(3),
              scaleSettings.units,
            ].map(escapeCsvField).join(",") + "\n";
          }
        }
      }
    });

    return csvContent;
  }

  static calculateDistance(
    pointA: Point,
    pointB: Point,
    scaleSettings: ScaleSettings,
    coords: Point[]
  ): number | null {
    if (scaleSettings.pointAId === null || scaleSettings.pointAId === undefined ||
      scaleSettings.pointBId === null || scaleSettings.pointBId === undefined ||
      scaleSettings.value === null || scaleSettings.value <= 0) {
      return null;
    }

    const pixelDistance = Math.sqrt(
      Math.pow(pointB.x - pointA.x, 2) + Math.pow(pointB.y - pointA.y, 2)
    );

    const scalePointA = coords.find(
      (p) => p.id === scaleSettings.pointAId
    );
    const scalePointB = coords.find(
      (p) => p.id === scaleSettings.pointBId
    );

    if (!scalePointA || !scalePointB) {
      return null;
    }

    const scalePixelDistance = Math.sqrt(
      Math.pow(scalePointB.x - scalePointA.x, 2) +
        Math.pow(scalePointB.y - scalePointA.y, 2)
    );

    if (scalePixelDistance === 0) {
      return null;
    }
    const realDistance = (pixelDistance / scalePixelDistance) * scaleSettings.value;

    return realDistance;
  }
  static async downloadTpsFile(coords: Point[], imageName: string): Promise<void> {
    try {
      const tpsContent = this.createTpsContent(coords, imageName);
      const blob = new Blob([tpsContent], { type: "text/plain" });
      await this.downloadFile(blob, `${this.baseName(imageName)}.tps`);
      console.log("TPS file downloaded successfully:", imageName);
    } catch (error) {
      console.error("Error downloading TPS file:", error);
      throw error;
    }
  }
  static async downloadFile(blob: Blob, filename: string): Promise<void> {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  static async exportAllData(
    images: Array<{
      name: string;
      coords: Point[];
      originalCoords?: Point[];
      reviewStatus?: string;
      sourceName?: string;
      card?: CardResult;
      model_provenance?: Record<string, unknown>;
      imageSets: { original: string };
    }>,
    currentIndex: number,
    currentScatterData: Point[],
    originalScatterData: Point[],
    createImageWithPointsBlob: (index: number, name: string) => Promise<Blob>,
    measurements: Measurement[],
    scaleSettings: ScaleSettings
  ): Promise<{ totalFiles: number; failedFiles: number; successfulFiles: number }> {
    const downloadPromises: Promise<{ name: string; tpsContent: string; imageBlob?: Blob }>[] = [];
    const zip = new JSZip();
    console.log(currentScatterData);
    for (let i = 0; i < images.length; i++) {
      const originalCoords =
        i === currentIndex
          ? originalScatterData
          : images[i].originalCoords || images[i].coords;

      const payload = {
        coords: originalCoords,
        name: images[i].sourceName ?? images[i].name
      };

      const processPromise = (async (): Promise<{ name: string; tpsContent: string; imageBlob?: Blob }> => {
        try {
          const tpsContent = this.createTpsContent(originalCoords, images[i].name);

          // A card-only upload has no landmarks to annotate. The annotation
          // endpoint rejects empty arrays, but the card and review still export.
          if (images[i].reviewStatus && originalCoords.length === 0) {
            return { name: images[i].name, tpsContent: "" };
          }
          const result = await ApiService.exportScatterData(payload);
          console.log(`Processed data for ${images[i].name}:`, result);

          let imageBlob: Blob | undefined;
          if (result.image_urls && result.image_urls.length > 0) {
            const advertisedUrl = result.image_urls[0];
            const base = await getApiUrl();
            const imageUrl = advertisedUrl.startsWith('http')
              ? advertisedUrl
              : `${base}${advertisedUrl.startsWith('/') ? '' : '/'}${advertisedUrl}`;

            try {
              imageBlob = await ApiService.downloadAnnotatedImage(imageUrl);
            } catch (imageError) {
              console.warn(`Failed to fetch annotated image for ${images[i].name}:`, imageError);
            }
          } else {
            console.warn(`Backend processing failed for ${images[i].name}, but continuing with TPS file`);
          }
          if (!imageBlob) {
            try {
              imageBlob = await createImageWithPointsBlob(i, images[i].name);
            } catch (overlayError) {
              console.warn(`Failed to create overlay image for ${images[i].name}:`, overlayError);
            }
          }

          return {
            name: images[i].name,
            tpsContent,
            imageBlob
          };
        } catch (error) {
          console.error(`Error processing ${images[i].name}:`, error);
          const tpsContent = this.createTpsContent(originalCoords, images[i].name);
          return {
            name: images[i].name,
            tpsContent
          };
        }
      })();

      downloadPromises.push(processPromise);
    }

    try {
      const results = await Promise.allSettled(downloadPromises);

      const successfulResults = results
        .filter((result): result is PromiseFulfilledResult<{ name: string; tpsContent: string; imageBlob?: Blob }> =>
          result.status === 'fulfilled')
        .map(result => result.value);

      if (successfulResults.length === 0) {
        throw new Error('No files were processed successfully');
      }

      successfulResults.forEach(result => {
        const baseName = this.baseName(result.name);
        
        if (result.tpsContent) zip.file(`${baseName}.tps`, result.tpsContent);
        const image = images.find(image => image.name === result.name);
        if (image?.model_provenance) {
          zip.file(`${baseName}.model.json`, JSON.stringify(image.model_provenance, null, 2));
        }
        if (result.imageBlob) {
          zip.file(`annotated_${baseName}.png`, result.imageBlob);
        }
      });
      const csvContent = this.createCsvContent(measurements, scaleSettings, images.map((img, i) => ({
        name: img.name,
        coords: i === currentIndex ? originalScatterData : img.originalCoords ?? img.coords,
        reviewStatus: img.reviewStatus,
      })));
      // A specimen with no landmark pairs still needs a row in the review log.
      if (images.some(image => image.reviewStatus)) {
        const rows = images.map(image => [image.name, image.sourceName ?? image.name, image.reviewStatus ?? "unreviewed"]);
        // TPS rows follow the source order. Landmark IDs instead follow digit
        // identity, so keep an explicit map even for incomplete detections.
        const mapping = images.flatMap((image, i) =>
          (i === currentIndex ? originalScatterData : image.originalCoords ?? image.coords)
            .map((point, index) => [image.name, index + 1, point.id + 1])
        );
        zip.file("landmarks.csv", [["Image", "TPS row", "Landmark"], ...mapping]
          .map(row => row.map(escapeCsvField).join(",")).join("\n") + "\n");
        zip.file("review.csv", [["Image", "Source", "Review Status"], ...rows]
          .map(row => row.map(escapeCsvField).join(",")).join("\n") + "\n");
      }
      const cards = images.flatMap(({ name, card }) => card ? [{ name, ...card }] : []);
      if (cards.length) {
        const fields = [...new Set(cards.flatMap(card => Object.keys(card.entries)))];
        const rows = cards.map(({ name, scan, entries }) => [
          name, scan.scan_id, ...fields.map(field => {
            const value = entries[field];
            if (value === null) return "uncertain";
            const text = String(value ?? "");
            // Treat handwriting as text in spreadsheets. Preserve exact values in JSON.
            return /^[\s]*[=+@-]/.test(text) ? "'" + text : text;
          }),
        ]);
        zip.file("cards.csv", [["Image", "scan_id", ...fields], ...rows]
          .map(row => row.map(escapeCsvField).join(",")).join("\n") + "\n");
        zip.file("cards.json", JSON.stringify(cards.map(({ name, scan, entries }) => ({ name, scan, entries })), null, 2));
      }
      zip.file("measurements.csv", csvContent);
      const zipBlob = await zip.generateAsync({ type: 'blob' });
      await this.downloadFile(zipBlob, `lizard_analysis_${new Date().toISOString().split('T')[0]}.zip`);
      const failures = results.filter(r => r.status === 'rejected');
      return {
        totalFiles: images.length,
        failedFiles: failures.length,
        successfulFiles: successfulResults.length
      };
    } catch (error) {
      console.error('Export error:', error);
      throw error;
    }
  }
}
